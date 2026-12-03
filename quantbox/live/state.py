"""C0-C 持久状态与确定性客户端ID。

进程崩溃后重启，靠 logs/perp_demo_state.json 恢复"最后处理到哪根K线、
托管了哪些仓位/止损、哪些订单意图已提交"。日志不是状态源，不能靠解析日志恢复。

确定性 clOrdId/algoClOrdId：由 strategy+symbol+timeframe+closed_bar_ts+action 生成，
同一 bar 同一 action 永远生成同一 ID。重启后重试用同 ID 查询，交易所按 clOrdId 去重，
不会产生重复订单。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 3
_MAX_RECENT_ACTIONS = 50

# OKX clOrdId 规则：大小写字母数字，≤32 字符。
_ALNUM_RE = re.compile(r"^[A-Za-z0-9]+$")


@dataclass
class ManagedPosition:
    """state 里记录的托管仓位。"""

    symbol: str
    qty: float  # 有符号：正=多，负=空
    entry: float
    algo_id: str | None = None  # 对应的原生止损 algoId
    algo_cl_ord_id: str | None = None
    owner: str = ""  # 策略名（配置指纹的一部分）


@dataclass
class OrderIntent:
    """下单意图：记录 clOrdId -> 实际状态，用于幂等去重。"""

    cl_ord_id: str
    symbol: str
    side: str  # buy/sell
    qty: float
    action: str  # open/close/reduce
    closed_bar_ts: str
    status: str = "pending"  # pending/submitted/filled/failed
    exchange_order_id: str = ""
    filled_qty: float = 0.0
    created_at: str = ""
    updated_at: str = ""


@dataclass
class PerpDemoState:
    """perp-demo 的持久状态。原子写入 logs/perp_demo_state.json。"""

    schema_version: int = SCHEMA_VERSION
    strategy: str = ""
    symbols: list[str] = field(default_factory=list)
    timeframe: str = ""
    leverage: float = 5.0
    config_hash: str = ""
    last_processed_closed_bar: str | None = None
    managed_positions: dict[str, ManagedPosition] = field(default_factory=dict)
    order_intents: dict[str, OrderIntent] = field(default_factory=dict)
    algo_stop_ids: dict[str, str] = field(default_factory=dict)  # symbol -> algoId
    recent_actions: list[dict] = field(default_factory=list)
    reconciled_at: str | None = None
    # R2.1-B2: account guard 的日界/连续止损状态，以及实际持仓的相关簇归属。
    account_risk_state: dict[str, Any] = field(default_factory=dict)
    risk_clusters: dict[str, str] = field(default_factory=dict)
    # 完整 StopPlan canonical payload；重启后恢复 plan_hash/client_id/止损价同源身份。
    stop_plans: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PerpDemoState":
        # 向前兼容：缺字段用默认值
        managed = {}
        for sym, mp in (d.get("managed_positions") or {}).items():
            if isinstance(mp, dict):
                managed[sym] = ManagedPosition(**{k: mp.get(k) for k in ManagedPosition.__dataclass_fields__})
        intents = {}
        for cid, oi in (d.get("order_intents") or {}).items():
            if isinstance(oi, dict):
                intents[cid] = OrderIntent(**{k: oi.get(k) for k in OrderIntent.__dataclass_fields__})
        return cls(
            schema_version=SCHEMA_VERSION,
            strategy=d.get("strategy", ""),
            symbols=d.get("symbols", []),
            timeframe=d.get("timeframe", ""),
            leverage=d.get("leverage", 5.0),
            config_hash=d.get("config_hash", ""),
            last_processed_closed_bar=d.get("last_processed_closed_bar"),
            managed_positions=managed,
            order_intents=intents,
            algo_stop_ids=d.get("algo_stop_ids", {}),
            recent_actions=d.get("recent_actions", []),
            reconciled_at=d.get("reconciled_at"),
            account_risk_state=(
                dict(d.get("account_risk_state") or {})
                if isinstance(d.get("account_risk_state") or {}, dict)
                else {}
            ),
            risk_clusters=(
                {str(k): str(v) for k, v in (d.get("risk_clusters") or {}).items()}
                if isinstance(d.get("risk_clusters") or {}, dict)
                else {}
            ),
            stop_plans=(
                {str(k): dict(v) for k, v in (d.get("stop_plans") or {}).items() if isinstance(v, dict)}
                if isinstance(d.get("stop_plans") or {}, dict)
                else {}
            ),
        )


def load_state(path: str | Path) -> PerpDemoState | None:
    """加载状态文件。不存在/损坏返回 None（不崩溃，调用方按空状态处理）。"""
    p = Path(path)
    if not p.exists():
        return None
    try:
        raw = p.read_text(encoding="utf-8")
        d = json.loads(raw)
        if not isinstance(d, dict):
            return None
        return PerpDemoState.from_dict(d)
    except Exception:  # noqa: BLE001 损坏/半写 -> None，不崩溃
        return None


def save_state(path: str | Path, state: PerpDemoState) -> None:
    """原子 tmp+replace 写入状态文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(state.to_dict(), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    tmp.replace(p)


def make_config_hash(strategy: str, symbols: list[str], timeframe: str, leverage: float) -> str:
    """配置指纹：检测配置漂移。"""
    raw = f"{strategy}|{','.join(sorted(symbols))}|{timeframe}|{leverage}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def make_cl_ord_id(
    strategy: str, symbol: str, timeframe: str, closed_bar_ts: str, action: str
) -> str:
    """确定性普通订单 clOrdId。

    同一 strategy+symbol+timeframe+closed_bar_ts+action 永远生成同一 ID。
    重启后重试用同 ID 查询，交易所按 clOrdId 去重。
    ≤32 字符，全字母数字（OKX 规则）。
    """
    raw = f"{strategy}|{symbol}|{timeframe}|{closed_bar_ts}|{action}"
    digest = hashlib.md5(raw.encode()).hexdigest()[:24]
    cid = f"qb{digest}"
    assert _ALNUM_RE.match(cid), f"clOrdId 含非字母数字: {cid}"
    assert len(cid) <= 32, f"clOrdId 超长: {len(cid)}"
    return cid


def make_algo_cl_ord_id(
    strategy: str, symbol: str, timeframe: str, closed_bar_ts: str, action: str
) -> str:
    """确定性算法止损 algoClOrdId。同 make_cl_ord_id 但前缀区分。"""
    raw = f"algo|{strategy}|{symbol}|{timeframe}|{closed_bar_ts}|{action}"
    digest = hashlib.md5(raw.encode()).hexdigest()[:24]
    cid = f"qa{digest}"
    assert _ALNUM_RE.match(cid), f"algoClOrdId 含非字母数字: {cid}"
    assert len(cid) <= 32, f"algoClOrdId 超长: {len(cid)}"
    return cid


def record_action(state: PerpDemoState, action: str, **details: Any) -> None:
    """记录最近动作到 state.recent_actions（环形缓冲，最多 _MAX_RECENT_ACTIONS 条）。"""
    state.recent_actions.append({
        "ts": datetime.now(timezone.utc).isoformat(),
        "action": action,
        **details,
    })
    if len(state.recent_actions) > _MAX_RECENT_ACTIONS:
        state.recent_actions = state.recent_actions[-_MAX_RECENT_ACTIONS:]
