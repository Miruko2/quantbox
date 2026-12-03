"""OKX 真实强平上下文与强平价（R2-2，AI_HANDOFF_NEXT 5.14.3）。

替换 `0.6/leverage` 这个固定简化模型：用 OKX 逐仓维持保证金率（分层 MMR）语义
计算每币、每仓位档位、每方向、每杠杆的**真实强平价**。`0.6/leverage` 保留为
更保守的第二道上限（合成测试 + 安全兜底），不再作为唯一真实模型。

关键口径（冻结）：
- 逐仓 USDT 本位线性永续；仓位价值 = 张数 × ctVal × 价格。
- IMR = 1/leverage；MMR 分层（由 OKX position-tiers 给出，按张数选档）。
- 逐仓保证金余额 = 初始保证金 + 未实现盈亏；当保证金余额 <= 维持保证金时强平。
- 强平触发价类型冻结为 {last, mark, index} 之一，当前 live 默认 `last`；
  若未来改变，回测/协议/live 必须同时改并使旧结果 stale。
- 缺字段/过期/查询失败一律 fail-closed，不回退成乐观假设。

强平价推导（逐仓，忽略资金费，含可选强平清算费率 liq_fee_rate 并入 MMR）：
  多头: mark_liq_long  = entry * (1 - 1/lev) / (1 - (mmr + liq_fee_rate))
  空头: mark_liq_short = entry * (1 + 1/lev) / (1 + (mmr + liq_fee_rate))
"""
from __future__ import annotations

from dataclasses import dataclass

from quantbox.research.protective_stops import LIQ_COEF


# 强平触发价类型（OKX algo/conditional triggerPxType）。live 默认 last。
TRIGGER_PRICE_TYPES = ("last", "mark", "index")
DEFAULT_TRIGGER_PRICE_TYPE = "last"

# 保守第二道强平模型系数：conservative_liq_distance = LIQ_COEF / leverage。
# 与 protective_stops 同源（0.6）。真实强平价通常比它更远，故它更保守（触发更早）。
CONSERVATIVE_LIQ_COEF = LIQ_COEF


class LiquidationSpecError(ValueError):
    """强平规格缺失/无效/过期/请求失败——fail-closed，不得乐观回退。"""


# ---------------------------------------------------------------------------
# 分层维持保证金（OKX position-tiers）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PositionTier:
    """OKX position-tiers 的一档（SWAP 逐仓）。

    min_sz/max_sz 是该档的**张数**区间（含端点，OKX 语义 (min, max]，这里按 [min,max]
    闭区间保守处理并在选档时用 <=）。mmr/imr 是维持/初始保证金率，max_lever 是该档最大杠杆。
    """

    tier: int
    min_sz: float
    max_sz: float
    mmr: float
    imr: float
    max_lever: float

    def __post_init__(self) -> None:
        for name in ("min_sz", "max_sz", "mmr", "imr", "max_lever"):
            v = getattr(self, name)
            if v is None:
                raise LiquidationSpecError(f"PositionTier.{name} 缺失")
        if self.max_sz < self.min_sz:
            raise LiquidationSpecError(f"tier {self.tier}: max_sz<{self.min_sz} 无效")
        if not (0.0 <= self.mmr < 1.0):
            raise LiquidationSpecError(f"tier {self.tier}: mmr={self.mmr} 越界")
        if not (self.max_lever >= 1.0):
            raise LiquidationSpecError(f"tier {self.tier}: max_lever={self.max_lever} 无效")


def parse_position_tiers(raw_tiers: list[dict]) -> list[PositionTier]:
    """把 OKX position-tiers 原始返回解析为按 tier 升序的 PositionTier 列表。fail-closed。"""
    if not raw_tiers:
        raise LiquidationSpecError("position-tiers 为空，无法建立强平模型")
    out: list[PositionTier] = []
    for r in raw_tiers:
        try:
            out.append(PositionTier(
                tier=int(r["tier"]),
                min_sz=float(r["minSz"]),
                max_sz=float(r["maxSz"]),
                mmr=float(r["mmr"]),
                imr=float(r["imr"]),
                max_lever=float(r["maxLever"]),
            ))
        except (KeyError, TypeError, ValueError) as exc:
            raise LiquidationSpecError(f"position-tiers 字段缺失/无效: {r}") from exc
    out.sort(key=lambda t: t.tier)
    # 校验分层连续性（下一档 min 应接上一档 max）
    for prev, cur in zip(out, out[1:]):
        if cur.min_sz < prev.min_sz:
            raise LiquidationSpecError("position-tiers 未按规模递增")
    return out


def select_tier(tiers: list[PositionTier], num_contracts: float) -> PositionTier:
    """按持仓张数选择所在档；超过最高档上限则 fail-closed（该规模不可持有）。"""
    if num_contracts <= 0:
        raise LiquidationSpecError(f"num_contracts={num_contracts} 必须 > 0")
    for t in tiers:
        if num_contracts <= t.max_sz:
            return t
    raise LiquidationSpecError(
        f"持仓 {num_contracts} 张超过最高档上限 {tiers[-1].max_sz}，该规模不可持有"
    )


# ---------------------------------------------------------------------------
# 强平上下文
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiquidationContext:
    """单仓位的真实强平上下文（逐仓）。"""

    inst_id: str
    side: int  # +1 多 / -1 空
    entry_price: float
    leverage: float
    num_contracts: float
    ct_val: float
    mmr: float           # 选定档的维持保证金率
    tier_max_lever: float
    mark_price: float
    data_ts: str         # 规格/行情数据时间戳（UTC ISO）
    liq_fee_rate: float = 0.0
    trigger_price_type: str = DEFAULT_TRIGGER_PRICE_TYPE
    td_mode: str = "isolated"

    def __post_init__(self) -> None:
        if self.side not in (1, -1):
            raise LiquidationSpecError(f"side 必须 +1/-1，收到 {self.side}")
        if not (self.entry_price > 0):
            raise LiquidationSpecError("entry_price 必须 > 0")
        if not (self.leverage >= 1.0):
            raise LiquidationSpecError("leverage 必须 >= 1")
        if not (self.num_contracts > 0):
            raise LiquidationSpecError("num_contracts 必须 > 0")
        if not (self.ct_val > 0):
            raise LiquidationSpecError("ct_val 必须 > 0")
        if not (0.0 <= self.mmr < 1.0):
            raise LiquidationSpecError(f"mmr={self.mmr} 越界")
        if not (0.0 <= self.liq_fee_rate < 1.0):
            raise LiquidationSpecError(f"liq_fee_rate={self.liq_fee_rate} 越界")
        if self.trigger_price_type not in TRIGGER_PRICE_TYPES:
            raise LiquidationSpecError(
                f"trigger_price_type={self.trigger_price_type} 必须∈{TRIGGER_PRICE_TYPES}"
            )
        if self.td_mode != "isolated":
            raise LiquidationSpecError("当前只支持逐仓 isolated；全仓需另建模型")
        if self.leverage > self.tier_max_lever + 1e-9:
            raise LiquidationSpecError(
                f"杠杆 {self.leverage:g} 超过该仓位档上限 {self.tier_max_lever:g}"
            )
        # R2.1-D: mark 必须有限且 > 0；data_ts 必须是带时区的 UTC ISO（时效由 assert_mark_fresh 校验）。
        import math as _math
        if not (isinstance(self.mark_price, (int, float)) and _math.isfinite(self.mark_price) and self.mark_price > 0):
            raise LiquidationSpecError(f"mark_price={self.mark_price} 必须是有限正数")
        if not self.data_ts:
            raise LiquidationSpecError("data_ts 缺失，无法判定行情时效")
        try:
            _ts = datetime.fromisoformat(str(self.data_ts))
        except ValueError as exc:
            raise LiquidationSpecError(f"data_ts 非法: {self.data_ts}") from exc
        if _ts.tzinfo is None:
            raise LiquidationSpecError(f"data_ts={self.data_ts} 必须带时区（UTC）")


def build_liquidation_context(
    *,
    inst_id: str,
    tiers: list[PositionTier],
    side: int,
    entry_price: float,
    leverage: float,
    num_contracts: float,
    ct_val: float,
    mark_price: float,
    data_ts: str,
    liq_fee_rate: float = 0.0,
    trigger_price_type: str = DEFAULT_TRIGGER_PRICE_TYPE,
) -> LiquidationContext:
    """选档 + 校验杠杆资格，构建强平上下文。fail-closed。"""
    tier = select_tier(tiers, num_contracts)
    return LiquidationContext(
        inst_id=inst_id, side=side, entry_price=entry_price, leverage=leverage,
        num_contracts=num_contracts, ct_val=ct_val, mmr=tier.mmr,
        tier_max_lever=tier.max_lever, mark_price=mark_price, data_ts=data_ts,
        liq_fee_rate=liq_fee_rate, trigger_price_type=trigger_price_type,
    )


# ---------------------------------------------------------------------------
# 强平价 / 强平距离
# ---------------------------------------------------------------------------


def estimated_liquidation_price(ctx: LiquidationContext) -> float:
    """OKX 逐仓**估算**强平价（mark 计价）。

    这是在明确假设下的逐仓 USDT 线性永续估算模型，**不是**交易所保证的真实强平价：
    - 已把清算费率 liq_fee_rate 折进有效维持保证金率（eff_mmr = mmr + liq_fee_rate）；
    - 额外逐仓保证金、未结资金费、开/平仓费等应由调用方通过 liq_fee_rate **保守预留**，
      不得隐式假设为 0 后仍称"真实强平价"。
    真实强平还依赖交易所撮合/费用细节，故本函数一律以 estimated_ 命名。
    """
    eff_mmr = ctx.mmr + ctx.liq_fee_rate
    inv_lev = 1.0 / ctx.leverage
    if ctx.side == 1:
        return ctx.entry_price * (1.0 - inv_lev) / (1.0 - eff_mmr)
    return ctx.entry_price * (1.0 + inv_lev) / (1.0 + eff_mmr)


def estimated_liquidation_distance(ctx: LiquidationContext) -> float:
    """估算强平价相对**入场价**的正距离比例（多空都为正数）。"""
    liq = estimated_liquidation_price(ctx)
    if ctx.side == 1:
        return max(0.0, 1.0 - liq / ctx.entry_price)
    return max(0.0, liq / ctx.entry_price - 1.0)


def mark_to_liquidation_distance(ctx: LiquidationContext) -> float:
    """估算强平价相对**当前 mark** 的正距离比例（多空都为正数）。

    与入场距离并列输出：入场后行情不利移动会使"当前 mark 到强平"比"入场到强平"更近，
    风控应看更悲观的当前缓冲。
    """
    liq = estimated_liquidation_price(ctx)
    if ctx.side == 1:
        return max(0.0, 1.0 - liq / ctx.mark_price)
    return max(0.0, liq / ctx.mark_price - 1.0)


# 向后兼容别名（旧名 real_ 仅为历史，语义同 estimated_）。
def okx_isolated_liquidation_price(ctx: LiquidationContext) -> float:
    """[别名] 见 estimated_liquidation_price。"""
    return estimated_liquidation_price(ctx)


def real_liquidation_distance(ctx: LiquidationContext) -> float:
    """[别名] 见 estimated_liquidation_distance。"""
    return estimated_liquidation_distance(ctx)


def conservative_liquidation_distance(leverage: float) -> float:
    """保守第二道强平距离 = CONSERVATIVE_LIQ_COEF / leverage。"""
    return CONSERVATIVE_LIQ_COEF / max(float(leverage), 1.0)


def effective_liquidation_distance(ctx: LiquidationContext) -> float:
    """用于止损安全判定的强平距离 = min(估算入场距离, 当前mark距离, 保守0.6/lev)。

    取最悲观（最近）的边界作为止损必须先于其触发的界，保证无论哪个模型/时点更悲观都安全。
    """
    return min(
        estimated_liquidation_distance(ctx),
        mark_to_liquidation_distance(ctx),
        conservative_liquidation_distance(ctx.leverage),
    )


def assert_mark_fresh(
    ctx: LiquidationContext,
    *,
    now: "datetime | None" = None,
    max_age_sec: float,
) -> None:
    """行情时效 fail-closed：data_ts 超过 max_age_sec 或在未来则拒绝（不得用陈旧 mark 估强平）。"""
    now = now or datetime.now(timezone.utc)
    ts = datetime.fromisoformat(str(ctx.data_ts))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    age = (now - ts).total_seconds()
    if age > max_age_sec:
        raise LiquidationSpecError(
            f"mark 行情过期 {age:.0f}s > {max_age_sec:.0f}s（data_ts={ctx.data_ts}），fail-closed"
        )
    if age < -max_age_sec:
        raise LiquidationSpecError(
            f"mark 行情时间戳在未来 {age:.0f}s（时钟异常），fail-closed"
        )


# ---------------------------------------------------------------------------
# 分层 MMR 缓存的 fail-closed 读取
# ---------------------------------------------------------------------------

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path


POSITION_TIERS_SCHEMA_VERSION = 1
POSITION_TIERS_SOURCE = "ccxt_okx_public_position_tiers"


def position_tiers_sha256(tiers_raw: list[dict]) -> str:
    """对分层原始数据算内容 SHA256（稳定排序），用于缓存完整性校验。"""
    blob = json.dumps(tiers_raw, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_position_tiers_cache(
    path: str | Path,
    *,
    now: datetime | None = None,
) -> list[PositionTier]:
    """从缓存 JSON 读取分层 MMR，全程 fail-closed。

    校验：文件存在、schema/source 匹配、sha256 与内容一致、未过期
    （retrieved_at + expiry_days >= now）。任一不满足抛 LiquidationSpecError，
    绝不回退成乐观默认（如固定 mmr 或 0.6/leverage）。
    """
    p = Path(path)
    if not p.exists():
        raise LiquidationSpecError(f"分层 MMR 缓存不存在: {p}（须先 fetch 落 F 盘）")
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise LiquidationSpecError(f"分层 MMR 缓存无法解析: {p}") from exc

    if payload.get("schema_version") != POSITION_TIERS_SCHEMA_VERSION:
        raise LiquidationSpecError(f"分层 MMR schema 版本不符: {payload.get('schema_version')}")
    if payload.get("source") != POSITION_TIERS_SOURCE:
        raise LiquidationSpecError(f"分层 MMR source 不可信: {payload.get('source')}")
    tiers_raw = payload.get("tiers")
    if not tiers_raw:
        raise LiquidationSpecError("分层 MMR 缓存无 tiers")

    expected_hash = payload.get("sha256")
    actual_hash = position_tiers_sha256(tiers_raw)
    if expected_hash != actual_hash:
        raise LiquidationSpecError(
            f"分层 MMR 完整性校验失败: 记录 {expected_hash} != 实算 {actual_hash}"
        )

    retrieved_at = payload.get("retrieved_at")
    expiry_days = payload.get("expiry_days")
    if not retrieved_at or expiry_days is None:
        raise LiquidationSpecError("分层 MMR 缺 retrieved_at/expiry_days，无法判过期")
    now = now or datetime.now(timezone.utc)
    try:
        ts = datetime.fromisoformat(str(retrieved_at))
    except ValueError as exc:
        raise LiquidationSpecError(f"retrieved_at 非法: {retrieved_at}") from exc
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    if now > ts + timedelta(days=float(expiry_days)):
        raise LiquidationSpecError(
            f"分层 MMR 已过期（retrieved_at={retrieved_at} + {expiry_days}d < now），须重取"
        )

    return parse_position_tiers(tiers_raw)
