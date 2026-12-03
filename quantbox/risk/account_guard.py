"""账户运行时风控器 AccountRiskGuard（R2.1-B，AI_HANDOFF_NEXT 5.15.3）。

把 R2-1 定义的账户风险预算（`RiskBudgetConfig`）从"只定义没人调用"变成
**每个 crypto futures 开仓在 broker.submit 之前必须先拿到 ALLOW 的运行时硬闸**。

设计要点：
- **纯状态机**：不 import broker、不联网。运行引擎每轮用真实账户快照调用 `sync_account`，
  再对每个待开篮子调用 `reserve_basket -> submit -> commit/release` 原子预留生命周期。
- **原子预留**：预留中的保证金/风险/名义都计入闸门，避免两个并发篮子各自看似合格、
  合计却击穿账户上限。
- **fail-closed**：账户/价格/状态未知或过期、plan 版本 stale、预算不足、进程重启后无法
  重建预留 —— 一律拒绝新开仓；reduceOnly / 紧急减仓 / 平仓永远放行。

九道硬门（5.15.3）：单腿风险、单篮风险、单币保证金、同方向保证金、相关簇保证金、
总保证金（20% 默认 / 25% 绝对硬上限）、gross 名义敞口、日亏损 2%、连续止损冷却，
外加状态未知/过期 fail-closed。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from quantbox.risk.risk_budget import RiskBudgetConfig
from quantbox.risk.stop_plan import StopPlan, StopPlanError, assert_plan_current


class AccountRiskError(ValueError):
    """账户风控状态非法（NaN/负数/缺字段）——fail-closed。"""


# 允许开仓的决策放行标记（reduceOnly/平仓无需预留，直接放行）。
@dataclass(frozen=True)
class RiskDecision:
    allow: bool
    reason: str
    basket_id: str = ""
    reserved_margin: float = 0.0
    reserved_planned_loss: float = 0.0
    reserved_notional: float = 0.0


@dataclass
class _Reservation:
    basket_id: str
    plans: tuple[StopPlan, ...]
    clusters: dict[str, str]
    margin: float
    notional: float
    planned_loss: float
    per_symbol_margin: dict[str, float]
    per_direction_margin: dict[int, float]
    per_cluster_margin: dict[str, float]
    committed: bool = False


@dataclass
class AccountState:
    """运行引擎每轮喂入的真实账户快照（只含"已确认"的实际持仓）。"""

    equity: float
    available_usdt: float
    used_margin: float                       # 已确认持仓占用保证金
    gross_notional: float                    # 已确认持仓 gross 名义
    per_symbol_margin: dict[str, float] = field(default_factory=dict)
    per_direction_margin: dict[int, float] = field(default_factory=dict)  # {1:多,-1:空}
    per_cluster_margin: dict[str, float] = field(default_factory=dict)
    realized_daily_loss: float = 0.0         # 当日已实现亏损（正数=亏了多少）
    unrealized_loss: float = 0.0             # 保守未实现亏损（正数=亏了多少）
    data_ts: str = ""                        # 快照 UTC ISO 时间戳

    def validate(self) -> None:
        def _fin(name: str, v: float, *, allow_zero: bool = True, nonneg: bool = True) -> None:
            if not (isinstance(v, (int, float)) and math.isfinite(v)):
                raise AccountRiskError(f"AccountState.{name}={v} 非有限数")
            if nonneg and v < 0:
                raise AccountRiskError(f"AccountState.{name}={v} 不得为负")
            if not allow_zero and v == 0:
                raise AccountRiskError(f"AccountState.{name} 不得为 0")

        _fin("equity", self.equity, allow_zero=False)
        _fin("available_usdt", self.available_usdt)
        _fin("used_margin", self.used_margin)
        _fin("gross_notional", self.gross_notional)
        _fin("realized_daily_loss", self.realized_daily_loss)
        _fin("unrealized_loss", self.unrealized_loss)
        for d, m in (("per_symbol_margin", self.per_symbol_margin),
                     ("per_cluster_margin", self.per_cluster_margin)):
            for k, v in m.items():
                _fin(f"{d}[{k}]", v)
        for k, v in self.per_direction_margin.items():
            if k not in (1, -1):
                raise AccountRiskError(f"per_direction_margin 键 {k} 必须是 +1/-1")
            _fin(f"per_direction_margin[{k}]", v)


class AccountRiskGuard:
    """账户运行时硬闸（fail-closed）。运行引擎在 futures 开仓前必须过它。"""

    def __init__(
        self,
        cfg: RiskBudgetConfig | None = None,
        *,
        max_state_age_sec: float = 120.0,
    ) -> None:
        self.cfg = cfg or RiskBudgetConfig()
        self.max_state_age_sec = float(max_state_age_sec)
        self._state: AccountState | None = None
        self._reservations: dict[str, _Reservation] = {}
        self._day: str | None = None
        self._day_start_equity: float = 0.0
        self._consecutive_stops: int = 0
        # 进程重启后未重建预留前，禁止一切新开仓（不得猜测为 0）。
        self._rebuild_required: bool = True

    # ------------------------------------------------------------------
    # 账户快照 + 生命周期事件
    # ------------------------------------------------------------------

    def sync_account(self, state: AccountState, *, now: datetime | None = None) -> None:
        """每轮用真实账户快照刷新基线状态。UTC 日界写死，不按结果调。"""
        state.validate()
        now = now or datetime.now(timezone.utc)
        day = now.date().isoformat()
        if self._day != day:
            # 新的 UTC 自然日：重置日初权益与连续止损冷却。
            self._day = day
            self._day_start_equity = max(state.equity, 0.0)
            self._consecutive_stops = 0
        self._state = state

    def record_protective_stop(self) -> None:
        """一次保护止损平仓：连续止损计数 +1（达到阈值进入冷却，拒绝开仓）。"""
        self._consecutive_stops += 1

    def record_profit_exit(self) -> None:
        """一次盈利平仓：连续止损清零。"""
        self._consecutive_stops = 0

    def reset_cooldown(self) -> None:
        """人工/协议明确恢复：清零连续止损冷却。"""
        self._consecutive_stops = 0

    @property
    def consecutive_stops(self) -> int:
        return self._consecutive_stops

    @property
    def paused_by_consecutive_stops(self) -> bool:
        return self._consecutive_stops >= self.cfg.consecutive_stop_pause

    def export_runtime_state(self) -> dict:
        """Return the small durable subset needed to preserve day/cooldown gates across restart."""
        return {
            "day": self._day,
            "day_start_equity": self._day_start_equity,
            "consecutive_stops": self._consecutive_stops,
        }

    def restore_runtime_state(self, payload: dict | None) -> None:
        """Restore day/cooldown counters. Invalid state fails closed by raising AccountRiskError."""
        if payload in (None, {}):
            return
        if not isinstance(payload, dict):
            raise AccountRiskError("account risk runtime state 必须为对象")
        day = payload.get("day")
        if day is not None:
            try:
                date.fromisoformat(str(day))
            except ValueError as exc:
                raise AccountRiskError(f"account risk day 非法: {day}") from exc
        try:
            start_equity = float(payload.get("day_start_equity", 0.0))
            consecutive = int(payload.get("consecutive_stops", 0))
        except (TypeError, ValueError) as exc:
            raise AccountRiskError("account risk runtime state 数值非法") from exc
        if not math.isfinite(start_equity) or start_equity < 0:
            raise AccountRiskError("account risk day_start_equity 非法")
        if consecutive < 0:
            raise AccountRiskError("account risk consecutive_stops 不得为负")
        self._day = str(day) if day is not None else None
        self._day_start_equity = start_equity
        self._consecutive_stops = consecutive

    # ------------------------------------------------------------------
    # 进程重启：预留重建
    # ------------------------------------------------------------------

    def mark_rebuild_required(self) -> None:
        """标记需要重建（进程刚启动或检测到不一致）。"""
        self._rebuild_required = True
        self._reservations.clear()

    def rebuild_reservations(self, reservations: list[_Reservation] | None) -> None:
        """用实际持仓 + pending 订单重建预留；无法重建就保持 fail-closed。

        传入 None 表示重建失败（数据缺失），继续拒绝新开仓。传入列表（可空）表示
        重建成功（空列表=当前无未提交预留），解除 fail-closed。
        """
        if reservations is None:
            self._rebuild_required = True
            return
        self._reservations = {r.basket_id: r for r in reservations}
        self._rebuild_required = False

    @property
    def rebuild_required(self) -> bool:
        return self._rebuild_required

    # ------------------------------------------------------------------
    # 聚合：基线 + 活跃预留 + 候选篮子
    # ------------------------------------------------------------------

    def _plan_contrib(self, plans: tuple[StopPlan, ...], clusters: dict[str, str]):
        margin = notional = planned_loss = 0.0
        per_sym: dict[str, float] = {}
        per_dir: dict[int, float] = {}
        per_clu: dict[str, float] = {}
        for p in plans:
            margin += p.margin
            notional += p.notional
            planned_loss += p.planned_loss
            per_sym[p.symbol] = per_sym.get(p.symbol, 0.0) + p.margin
            per_dir[p.side] = per_dir.get(p.side, 0.0) + p.margin
            clu = clusters[p.symbol]
            per_clu[clu] = per_clu.get(clu, 0.0) + p.margin
        return margin, notional, planned_loss, per_sym, per_dir, per_clu

    def _reserved_totals(self):
        """当前所有活跃预留的合计（保证金/名义/各维度）。"""
        margin = notional = 0.0
        per_sym: dict[str, float] = {}
        per_dir: dict[int, float] = {}
        per_clu: dict[str, float] = {}
        for r in self._reservations.values():
            margin += r.margin
            notional += r.notional
            for s, v in r.per_symbol_margin.items():
                per_sym[s] = per_sym.get(s, 0.0) + v
            for d, v in r.per_direction_margin.items():
                per_dir[d] = per_dir.get(d, 0.0) + v
            for c, v in r.per_cluster_margin.items():
                per_clu[c] = per_clu.get(c, 0.0) + v
        return margin, notional, per_sym, per_dir, per_clu

    # ------------------------------------------------------------------
    # 核心：预留一个篮子（原子；含所有硬门）
    # ------------------------------------------------------------------

    def reserve_basket(
        self,
        basket_id: str,
        plans: list[StopPlan],
        *,
        clusters: dict[str, str] | None = None,
        now: datetime | None = None,
    ) -> RiskDecision:
        """对一个待开篮子做全部硬门检查并原子预留。fail-closed。"""
        # --- fail-closed 前置 ---
        if self._rebuild_required:
            return RiskDecision(False, "进程重启后预留未重建，fail-closed 拒绝开仓")
        if self._state is None:
            return RiskDecision(False, "账户状态未知（未 sync_account），fail-closed")
        st = self._state
        cfg = self.cfg
        eq = st.equity
        if not (eq > 0):
            return RiskDecision(False, f"权益 {eq} 无效，fail-closed")
        # 状态时效
        stale = self._state_is_stale(st.data_ts, now=now)
        if stale is not None:
            return RiskDecision(False, stale)
        if not basket_id:
            return RiskDecision(False, "basket_id 必须非空")
        if basket_id in self._reservations:
            return RiskDecision(False, f"basket_id={basket_id} 已存在预留（重复提交）")
        if not plans:
            return RiskDecision(False, "篮子无 StopPlan，禁止开仓")

        clusters = dict(clusters or {})
        # 每个 plan 必须是当前版本，且有簇归属（缺失则各自成簇，保守按独立簇）
        for p in plans:
            try:
                assert_plan_current(p)
            except StopPlanError as exc:
                return RiskDecision(False, f"StopPlan stale/非法：{exc}")
            if not (isinstance(p.margin, (int, float)) and math.isfinite(p.margin) and p.margin > 0):
                return RiskDecision(False, f"{p.symbol} plan.margin 非法")
            if not (isinstance(p.planned_loss, (int, float)) and math.isfinite(p.planned_loss) and p.planned_loss > 0):
                return RiskDecision(False, f"{p.symbol} plan.planned_loss 非法")
            clusters.setdefault(p.symbol, f"__solo__{p.symbol}")

        plans_t = tuple(plans)
        (c_margin, c_notional, c_ploss,
         c_sym, c_dir, c_clu) = self._plan_contrib(plans_t, clusters)

        # --- 门 8：日亏损（realized + 保守 unrealized）达 2% -> 拒绝所有新开仓 ---
        base_eq = self._day_start_equity if self._day_start_equity > 0 else eq
        day_loss = (st.realized_daily_loss + max(st.unrealized_loss, 0.0)) / base_eq
        if day_loss >= cfg.daily_loss_limit_pct - 1e-12:
            return RiskDecision(
                False,
                f"当日亏损 {day_loss:.2%} 已达上限 {cfg.daily_loss_limit_pct:.2%}，只允许减仓/平仓",
            )

        # --- 门 9：连续止损冷却 ---
        if self.paused_by_consecutive_stops:
            return RiskDecision(
                False,
                f"连续保护止损 {self._consecutive_stops} 次（阈值 {cfg.consecutive_stop_pause}），冷却中禁止开仓",
            )

        # --- 门 1：单腿风险预算 ---
        for p in plans_t:
            if p.planned_loss > eq * cfg.risk_per_leg_pct + 1e-9:
                return RiskDecision(
                    False,
                    f"{p.symbol} 单腿计划亏损 {p.planned_loss/eq:.3%} 超过单腿预算 {cfg.risk_per_leg_pct:.3%}",
                )

        # --- 门 2：单篮风险预算 ---
        if c_ploss > eq * cfg.risk_per_basket_pct + 1e-9:
            return RiskDecision(
                False,
                f"篮子计划亏损 {c_ploss/eq:.3%} 超过单篮预算 {cfg.risk_per_basket_pct:.3%}",
            )

        # 预留合计（其它并发篮子）
        (r_margin, r_notional, r_sym, r_dir, r_clu) = self._reserved_totals()

        # --- 门 3：单币保证金上限 ---
        for sym, m in c_sym.items():
            proj = st.per_symbol_margin.get(sym, 0.0) + r_sym.get(sym, 0.0) + m
            if proj > eq * cfg.max_per_symbol_margin_pct + 1e-9:
                return RiskDecision(
                    False,
                    f"{sym} 保证金将达 {proj/eq:.2%} 超过单币上限 {cfg.max_per_symbol_margin_pct:.2%}",
                )

        # --- 门 4：同方向保证金上限 ---
        for d, m in c_dir.items():
            proj = st.per_direction_margin.get(d, 0.0) + r_dir.get(d, 0.0) + m
            if proj > eq * cfg.max_same_direction_margin_pct + 1e-9:
                side_name = "多头" if d == 1 else "空头"
                return RiskDecision(
                    False,
                    f"{side_name}合计保证金将达 {proj/eq:.2%} 超过同方向上限 {cfg.max_same_direction_margin_pct:.2%}",
                )

        # --- 门 5：相关簇保证金上限 ---
        for clu, m in c_clu.items():
            proj = st.per_cluster_margin.get(clu, 0.0) + r_clu.get(clu, 0.0) + m
            if proj > eq * cfg.max_cluster_margin_pct + 1e-9:
                return RiskDecision(
                    False,
                    f"相关簇 {clu} 保证金将达 {proj/eq:.2%} 超过簇上限 {cfg.max_cluster_margin_pct:.2%}",
                )

        # --- 门 6：总保证金上限 ---
        proj_total = st.used_margin + r_margin + c_margin
        if proj_total > eq * cfg.max_total_margin_pct + 1e-9:
            return RiskDecision(
                False,
                f"总保证金将达 {proj_total/eq:.2%} 超过总上限 {cfg.max_total_margin_pct:.2%}",
            )

        # --- 门 7：gross 名义敞口上限 ---
        proj_gross = st.gross_notional + r_notional + c_notional
        if proj_gross > eq * cfg.max_account_gross_notional_mult + 1e-9:
            return RiskDecision(
                False,
                f"gross 名义将达 {proj_gross/eq:.2f}x 超过上限 {cfg.max_account_gross_notional_mult:.2f}x",
            )

        # 全部通过 -> 原子预留
        self._reservations[basket_id] = _Reservation(
            basket_id=basket_id, plans=plans_t, clusters=clusters,
            margin=c_margin, notional=c_notional, planned_loss=c_ploss,
            per_symbol_margin=c_sym, per_direction_margin=c_dir, per_cluster_margin=c_clu,
        )
        return RiskDecision(
            True, "ALLOW", basket_id=basket_id,
            reserved_margin=c_margin, reserved_planned_loss=c_ploss, reserved_notional=c_notional,
        )

    def commit(self, basket_id: str) -> None:
        """篮子成交确认：预留转为已提交（下一轮 sync 会把它并入真实持仓，再 release）。"""
        r = self._reservations.get(basket_id)
        if r is None:
            raise AccountRiskError(f"commit 未知预留 basket_id={basket_id}")
        r.committed = True

    def release(self, basket_id: str) -> None:
        """篮子被拒/撤单/失败/已并入真实持仓：释放预留。未知 id 幂等忽略。"""
        self._reservations.pop(basket_id, None)

    def has_reservation(self, basket_id: str) -> bool:
        return basket_id in self._reservations

    def active_reservation_ids(self) -> list[str]:
        return sorted(self._reservations)

    # ------------------------------------------------------------------
    # 单腿便捷接口 + reduceOnly 放行
    # ------------------------------------------------------------------

    def reserve_single(
        self,
        plan: StopPlan,
        *,
        cluster: str | None = None,
        now: datetime | None = None,
    ) -> RiskDecision:
        """单腿开仓便捷预留：用 plan.client_id 作为 basket_id。"""
        clusters = {plan.symbol: cluster} if cluster else None
        return self.reserve_basket(plan.client_id, [plan], clusters=clusters, now=now)

    @staticmethod
    def allow_reduce_only() -> RiskDecision:
        """reduceOnly / 紧急减仓 / 平仓永远放行，即使风险闸触发。"""
        return RiskDecision(True, "reduce-only always allowed")

    # ------------------------------------------------------------------
    def _state_is_stale(self, data_ts: str, *, now: datetime | None) -> str | None:
        """状态时效检查：无时间戳或超龄 -> 返回拒绝理由，否则 None。"""
        if not data_ts:
            return "账户快照缺 data_ts，无法判时效，fail-closed"
        try:
            ts = datetime.fromisoformat(data_ts)
        except ValueError:
            return f"账户快照 data_ts 非法：{data_ts}"
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        now = now or datetime.now(timezone.utc)
        age = (now - ts).total_seconds()
        if age > self.max_state_age_sec:
            return f"账户快照过期 {age:.0f}s > {self.max_state_age_sec:.0f}s，fail-closed"
        if age < -self.max_state_age_sec:
            return f"账户快照时间戳在未来 {age:.0f}s，时钟异常，fail-closed"
        return None
