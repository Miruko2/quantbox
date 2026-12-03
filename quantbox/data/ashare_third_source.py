"""全市场快照第三源适配器接口（P1-B，未授权冻结版）。

本模块是 ``AI_HANDOFF_NEXT.md`` 第 6 节 P1-B 的接口设计产物，**不包含真实拉取实现**。
冻结契约详见 ``docs/P1B_THIRD_SNAPSHOT_SOURCE_CONTRACT.md``。

授权前（无 Tushare token、无大陆采集节点授权）的强制行为：

- ``fetch_third_spot()`` 必须返回 ``ThirdSourceUnavailable``，即 fail-closed；不得静默
  返回伪数据、不得把 Baostock 逐股日线拼成伪同一时点估值快照。
- ``SpotSnapshotAdapter`` Protocol 仅用于约束未来实现的形状，本身不发起任何外呼。
- 现有东财 / 新浪适配器**不**被改造为该 Protocol 的实现；本模块不修改
  ``ashare.fetch_spot()`` 的降级链顺序，不新增第三个 try/except 分支。

授权后实现路径见契约文件第 11 节；本文件不构成接入许可。
"""

from __future__ import annotations

from datetime import date
from dataclasses import dataclass
import math
from typing import Protocol, runtime_checkable

import pandas as pd


# ---------------------------------------------------------------------------
# 白名单（冻结枚举，与 docs/P1B_THIRD_SNAPSHOT_SOURCE_CONTRACT.md 第 6/7 节一致）
# ---------------------------------------------------------------------------

#: 当前生产降级链中真正启用的来源。候选源不得提前出现在这里。
ENABLED_SPOT_SOURCES: frozenset[str] = frozenset({"eastmoney", "sina"})

#: 授权后才允许启用的候选源（未授权时 ``fetch_third_spot`` 必须拒绝）。
CANDIDATE_THIRD_SOURCES: frozenset[str] = frozenset(
    {"tushare_daily_basic", "mainland_node_eastmoney"}
)

#: 仅用于 schema/文档识别的来源注册表，不代表候选源已经上线。
KNOWN_SPOT_SOURCES: frozenset[str] = ENABLED_SPOT_SOURCES | CANDIDATE_THIRD_SOURCES

#: 向后兼容名称；``whitelist`` 在本模块中严格表示“当前已启用”。
SPOT_SOURCE_WHITELIST: frozenset[str] = ENABLED_SPOT_SOURCES

#: 可以进入 PIT 的质量标签。核心字段不全的快照绝不能进入本集合。
ACCEPTED_SNAPSHOT_QUALITIES: frozenset[str] = frozenset(
    {"full", "rich_without_pct_60d"}
)

#: 只允许作为失败审计 reason 出现，不能作为成功 DataFrame 的质量标签。
REJECTED_SNAPSHOT_QUALITIES: frozenset[str] = frozenset({"degraded_partial_fields"})

#: 全部已知质量语义的注册表；注册不等于允许进入 PIT。
KNOWN_SNAPSHOT_QUALITIES: frozenset[str] = (
    ACCEPTED_SNAPSHOT_QUALITIES | REJECTED_SNAPSHOT_QUALITIES
)

#: 向后兼容名称；只包含允许进入 PIT 的两档质量。
SNAPSHOT_QUALITY_WHITELIST: frozenset[str] = ACCEPTED_SNAPSHOT_QUALITIES

#: 第三源成功输出的 13 个必需列和 2 个可选列。总列数最多 15。
REQUIRED_OUTPUT_COLUMNS: frozenset[str] = frozenset(
    {
        "symbol",
        "name",
        "close",
        "pct_change",
        "volume",
        "amount",
        "turnover",
        "pe_ttm",
        "pb",
        "market_cap",
        "float_cap",
        "spot_source",
        "snapshot_quality",
    }
)
OPTIONAL_OUTPUT_COLUMNS: frozenset[str] = frozenset({"pct_60d", "pct_ytd"})


# ---------------------------------------------------------------------------
# 单位换算常量（冻结，与契约文件第 3.1 节一致；授权后实现必须严格沿用）
# ---------------------------------------------------------------------------

VOLUME_SHOU_PER_GU: float = 100.0          # 股 -> 手（新浪口径，Tushare 已是手则不除）
CAP_YUAN_PER_WAN: float = 10_000.0         # 万元 -> 元（新浪 mktcap/nmc、Tushare total_mv/circ_mv）
AMOUNT_YUAN_PER_QIAN: float = 1_000.0      # 千元 -> 元（Tushare amount 专用）


# ---------------------------------------------------------------------------
# 适配器接口（Protocol）
# ---------------------------------------------------------------------------


@runtime_checkable
class SpotSnapshotAdapter(Protocol):
    """全市场同一时点估值快照适配器的统一形状。

    任何第三源实现必须满足该 Protocol；现有东财 / 新浪适配器历史实现不强制改造，
    但新代码从第一天起即按此形状编写，便于未来统一治理。

    约束：

    - ``fetch()`` 一次性返回**全市场**快照，禁止逐股分多次请求后再拼接
      （P1-B 严禁的伪快照模式）。
    - 若底层 API 必须分页，分页必须在同一次 ``fetch()`` 调用内完成，且每页须带同一
      ``trade_date`` 过滤；任一页缺失即 fail-closed。
    - 返回的 DataFrame 必须已经过 ``ashare._normalise_spot`` + ``_validate_spot_snapshot``。
    - 不得内部写文件、写 PIT、调参、消费 validation/holdout、下单。
    - ``name`` 必须在候选源注册表中，``quality`` 必须在 PIT 允许白名单内。
    """

    name: str          # spot_source 候选注册表值
    quality: str       # snapshot_quality 白名单值
    timeout_s: float   # 来自 config.DataSourceGroup

    def fetch(self, *, market_date: date) -> pd.DataFrame:
        """返回全市场快照 DataFrame；任一失败必须抛异常，禁止返回半残表。"""
        ...


def validate_adapter_contract(adapter: SpotSnapshotAdapter) -> None:
    """验证候选适配器身份与静态配置，不触发网络请求。

    ``runtime_checkable`` Protocol 只能核对属性是否存在，无法核对取值。候选源接入前必须
    额外通过本函数，避免把“注册过的名称”误写成“已启用”，或让拒绝质量流入 PIT。
    """
    if not isinstance(adapter, SpotSnapshotAdapter):
        raise TypeError("third-source adapter does not satisfy SpotSnapshotAdapter")
    if adapter.name not in CANDIDATE_THIRD_SOURCES:
        raise ValueError(f"third-source adapter name is not a candidate: {adapter.name!r}")
    if adapter.name in ENABLED_SPOT_SOURCES:
        raise ValueError(f"third-source adapter shadows an enabled source: {adapter.name!r}")
    if adapter.quality not in ACCEPTED_SNAPSHOT_QUALITIES:
        raise ValueError(f"third-source adapter quality is not PIT-eligible: {adapter.quality!r}")
    timeout_s = float(adapter.timeout_s)
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"third-source adapter timeout must be finite and positive: {timeout_s!r}")


# ---------------------------------------------------------------------------
# fail-closed 入口
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThirdSourceUnavailable:
    """未授权时 ``fetch_third_spot`` 的 fail-closed 返回值。

    严格区分以下三种语义，避免被误读为"第三源已上线"：

    - ``reason="not_authorized"``：用户尚未授权 Tushare token / 大陆节点。
      这是当前唯一允许的状态。
    - ``reason="no_candidate_enabled"``：授权后但没有候选源在 config 中启用。
    - ``reason="all_candidates_failed"``：候选源全部失败，已降级回现有两源或空表。

    ``fetch_third_spot`` 在未授权时返回此对象而非抛异常，是为了让上层 ``fetch_spot()``
    能像现有两源失败时一样返回空表而不崩溃；但测试桩会断言 ``reason == "not_authorized"``。
    """

    reason: str
    detail: str = ""


def fetch_third_spot(*, market_date: date) -> pd.DataFrame | ThirdSourceUnavailable:
    """第三源入口（**未授权冻结版**）。

    当前实现严格 fail-closed：无 Tushare token、无大陆节点授权时返回
    ``ThirdSourceUnavailable(reason="not_authorized")``，不发起任何外呼、不返回伪数据。

    授权后实现路径见 ``docs/P1B_THIRD_SNAPSHOT_SOURCE_CONTRACT.md`` 第 11 节；本函数不
    构成接入许可，``ashare.fetch_spot()`` 在授权后才会新增第三 try/except 分支调用本函数。
    """
    if not isinstance(market_date, date):
        raise TypeError("market_date must be an explicit datetime.date")
    # 未授权：fail-closed。不得在此处读取环境变量 token、不得尝试联网。
    return ThirdSourceUnavailable(
        reason="not_authorized",
        detail=(
            f"P1-B 第三源未授权(market_date={market_date.isoformat()}; "
            "Tushare token / 大陆采集节点均未配置); "
            "fetch_third_spot 保持 fail-closed, 不返回任何伪快照。"
        ),
    )


__all__ = [
    "ACCEPTED_SNAPSHOT_QUALITIES",
    "AMOUNT_YUAN_PER_QIAN",
    "CAP_YUAN_PER_WAN",
    "CANDIDATE_THIRD_SOURCES",
    "ENABLED_SPOT_SOURCES",
    "KNOWN_SNAPSHOT_QUALITIES",
    "KNOWN_SPOT_SOURCES",
    "OPTIONAL_OUTPUT_COLUMNS",
    "REJECTED_SNAPSHOT_QUALITIES",
    "REQUIRED_OUTPUT_COLUMNS",
    "SNAPSHOT_QUALITY_WHITELIST",
    "SPOT_SOURCE_WHITELIST",
    "SpotSnapshotAdapter",
    "ThirdSourceUnavailable",
    "VOLUME_SHOU_PER_GU",
    "fetch_third_spot",
    "validate_adapter_contract",
]
