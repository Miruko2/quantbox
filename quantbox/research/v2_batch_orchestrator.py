# -*- coding: utf-8 -*-
"""⑤ 批次编排器：月度批次注册 + 批次报告 + 总止损状态机 + 账本对账。

CRYPTO_RESEARCH_PROGRAM_V2_PROPOSAL.md §2.3/§2.4/§4/§6/§12 的落地。编排器是
「日历」那一侧的机器：矿机（①）与层②只管产候选与拒候选，**什么时候注册、
注册几个、什么时候暂停、什么时候收官**由本模块按冻结规则算，不由会话临场判断。

本模块负责：

1. **批次描述符冻结与注册**（§2.3）：层②幸存者每批最多 5 个，一次性冻结进
   append-only 制品 `reports/v2_batches/batch_<id>.json`。硬约束：
   `registered_at <= forward_start`（事后补注册一律 fail-closed，与 A 股
   `hypothesis.py` 同一纪律）、注册日必须是每月 1 日（§6.4 写死）、成员必须
   是层②零 blocker 的幸存者（拿 blockers 非空的候选去注册 = 绕过层②）。
2. **层③前瞻窗口规则**（§2.3）：默认 14 天；候选信号频率低于每两日 1 次时
   延长到覆盖 >= 8 个独立 episode，上限 30 天。窗口按候选各自的频率算，
   注册时冻结，不许判决前再调。
3. **层④入场限量**（§2.4）：同期 <= 2 个，按**预注册排名规则**（DSR 校正后
   的回测分数）取 top；Holm 按同期成员数执行，复用
   `research.multiple_testing.holm_decisions`（单一实现，不再造第二份）。
4. **总止损状态机**（§4.2/§4.3）：连续 3 批零幸存 -> `paused` 且必须先出
   形态 A/B 诊断；6 个月无层④候选 -> `concluded`。
5. **矿机日志与账本对账**（§11.2 的正确版本）：原文写「批次结束时汇总登记入
   全局账本（source=miner）」--实施时发现这是**错的**：层②套件已在执行壳入口
   自动登记（source=layer2），编排器再登记一次要么被 trial_id 幂等吞掉、要么
   在语义漂移时变成双重计数。编排器的正确职责是**对账**：
   `generations.jsonl` 里每条 `outcome=evaluated` 都必须在账本里找到对应
   trial_id，且 `format_invalid` / 内部丢弃 / `near_duplicate` **必须不在**
   账本里（v2.3 的 N 语义）。对不上就 fail-closed，不放行注册。
6. **形态 A/B 归因 + 矿机质量前置诊断**（§4.2 + §12 Q5）：
   - 矿机质量差（`spec_gate_pass_rate < 0.8`）时先判 `miner_incompetent`--
     矿机笨不等于猎场枯竭，这个前置诊断是评审 Q5 明确要求的；
   - 形态 A = 层②零产出（矿机质量合格前提下）-> 猎场枯竭/数据纵深不足；
   - 形态 B = 层②有产出、层③团灭 -> 回测口径失真，去审执行壳与成本模型，
     **不是**换猎场；
   - 死因分布启发（§12 Q5）：只死门 2（多重检验）-> N 口径问题而非猎场问题；
     集中死门 1/7（成本厚度/洗牌）且叙事自洽 -> 猎场枯竭本体。

**本模块不做的事（诚实缺口，见提案 §14）**：层③的一致性/证伪判决本身
（regime 匹配分位 + 成本对账 + 行为对账）尚未建成--它需要 synthetic-only
执行器产出的前瞻观测制品，那个 schema 还不存在。`judge_layer3` 现在**只会
fail-closed 抛错**，不会给出任何判决：宁可没有判决，也不要一个凭空捏造的
前瞻观测格式和一个看起来能跑的假判决。

本模块不联网、不下单、不访问账户；所有制品 append-only。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quantbox.paths import REPORTS_DIR
from quantbox.research.multiple_testing import holm_decisions
from quantbox.research.v2_orthogonality import v1_mechanism_overlap
from quantbox.research.v2_trial_ledger import GlobalTrialLedger, trial_id_for_spec

BATCH_DIR = REPORTS_DIR / "v2_batches"
BATCH_SCHEMA_VERSION = 1

# —— 冻结规则常量（提案 §2.3/§2.4/§6；修改须开新版本留痕）——
REGISTRATION_DAY_OF_MONTH = 1        # §6.4 批次注册日写死每月 1 日
MAX_LAYER3_MEMBERS = 5               # §6.5
MAX_LAYER4_ENTRANTS = 2              # §2.4 入场限量
DEFAULT_FORWARD_DAYS = 14            # §2.3 默认前瞻窗口
MAX_FORWARD_DAYS = 30                # §2.3 低频候选延长上限
MIN_EPISODES_FOR_LOW_FREQUENCY = 8   # §2.3 低频候选须覆盖的独立 episode 数
LOW_FREQUENCY_EVENTS_PER_DAY = 0.5   # 低于「每两日 1 次」即视为低频
ZERO_SURVIVOR_BATCHES_TO_PAUSE = 3   # §4.2 连续 3 批零幸存自动暂停
MONTHS_WITHOUT_LAYER4_TO_CONCLUDE = 6  # §4.3 6 个月无层④候选收官
MINER_COMPETENCE_MIN_PASS_RATE = 0.8   # §12 Q5：规格闸通过率 < 80% 先修矿机
FAMILY_ALPHA = 0.05                  # 层④ Holm 的族 alpha（与 A 股族口径一致）

RANKING_RULE = (
    "layer2_dsr_desc_then_edge_over_cost_desc_then_spec_id_asc"
)
RANKING_RULE_NOTE = (
    "预注册排名规则（§2.4）：先按层② DSR 降序（多重检验校正后的分数），"
    "并列按 edge/cost 比降序，仍并列按 spec_id 升序--全确定性，不许看前瞻结果再排"
)


class OrchestratorError(RuntimeError):
    """批次编排违反冻结规则。fail-closed：不得降级放行。"""


# --------------------------------------------
# 层③前瞻窗口规则
# --------------------------------------------


def _window_days(spec: dict[str, Any]) -> int:
    start = date.fromisoformat(str(spec["backtest_window"]["start"])[:10])
    end = date.fromisoformat(str(spec["backtest_window"]["end"])[:10])
    return max((end - start).days, 1)


def forward_window_days(spec: dict[str, Any], n_events: int) -> dict[str, Any]:
    """按候选自身的信号频率算前瞻窗口（§2.3）。

    默认 14 天。若频率低于每两日 1 次，延长到覆盖 >= 8 个独立 episode，
    上限 30 天；上限仍覆盖不到 8 个 episode 时如实标注 `episodes_expected`
    （不假装够--功效不足是诚实结论，不是可以调窗口调掉的问题）。
    """
    if n_events <= 0:
        raise OrchestratorError("candidate has no events; refuse to size a window")
    per_day = n_events / _window_days(spec)
    if per_day >= LOW_FREQUENCY_EVENTS_PER_DAY:
        days = DEFAULT_FORWARD_DAYS
        reason = "default_14d_frequency_sufficient"
    else:
        needed = math.ceil(MIN_EPISODES_FOR_LOW_FREQUENCY / per_day)
        days = min(max(needed, DEFAULT_FORWARD_DAYS), MAX_FORWARD_DAYS)
        reason = (
            "extended_for_low_frequency"
            if needed <= MAX_FORWARD_DAYS
            else "capped_at_30d_power_shortfall_declared"
        )
    return {
        "forward_days": int(days),
        "events_per_day_backtest": round(per_day, 4),
        "episodes_expected": round(per_day * days, 2),
        "reason": reason,
    }


# --------------------------------------------
# 排名与选取
# --------------------------------------------


def _audit_score(audit: dict[str, Any]) -> tuple[float, float, str]:
    mt = audit.get("gate_2_multiple_testing") or {}
    dsr = mt.get("dsr")
    summary = audit.get("backtest_summary") or {}
    edge = summary.get("edge_over_cost_ratio")
    return (
        float(dsr) if dsr is not None else -1.0,
        float(edge) if edge is not None else -1e9,
        str(audit.get("spec_id") or ""),
    )


def rank_candidates(audits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按预注册排名规则排序（确定性；不看任何前瞻数据）。"""
    return sorted(
        audits,
        key=lambda a: (-_audit_score(a)[0], -_audit_score(a)[1], _audit_score(a)[2]),
    )


def select_layer3_members(audits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """层②幸存者 -> 层③成员（<= 5，按预注册排名取 top）。

    幸存 = `blockers` 为空。拿有 blocker 的候选注册就是绕过层②，直接拒。
    """
    for audit in audits:
        if audit.get("blockers"):
            raise OrchestratorError(
                f"{audit.get('spec_id')} still has layer-2 blockers "
                f"{audit['blockers']}; cannot register into layer 3"
            )
        if audit.get("eligible_for_validation") is not True:
            raise OrchestratorError(
                f"{audit.get('spec_id')} is not eligible_for_validation"
            )
    return rank_candidates(audits)[:MAX_LAYER3_MEMBERS]


def select_layer4_entrants(
    members: list[dict[str, Any]],
    *,
    consistency_passed: dict[str, bool],
    p_values: dict[str, float] | None = None,
) -> dict[str, Any]:
    """层④入场限量 <= 2（§2.4）+ Holm 按同期成员数校正。

    `consistency_passed`：层③一致性判决结果（spec_id -> 是否一致）。**只有层③
    判过的成员才有资格**；没判过的一律不算通过（fail-closed，不许默认放行）。
    `p_values` 缺省时不做显著性宣称，只给入场名单与 Holm 门槛说明。
    """
    eligible = [
        m for m in members
        if consistency_passed.get(str(m.get("spec_id"))) is True
    ]
    entrants = rank_candidates(eligible)[:MAX_LAYER4_ENTRANTS]
    out: dict[str, Any] = {
        "ranking_rule": RANKING_RULE,
        "max_entrants": MAX_LAYER4_ENTRANTS,
        "n_layer3_members": len(members),
        "n_consistency_passed": len(eligible),
        "entrants": [str(m.get("spec_id")) for m in entrants],
        "family_alpha": FAMILY_ALPHA,
        "holm_note": (
            "Holm 按同期成员数执行：成员越多，最优候选的门槛越高"
            "（5 个同期成员会把功效从 ~46% 压到 ~20%，§7）--这是限量 <= 2 的原因"
        ),
    }
    if p_values:
        padded = {
            str(m.get("spec_id")): float(p_values.get(str(m.get("spec_id")), 1.0))
            for m in members
        }
        out["holm_decisions"] = holm_decisions(padded, FAMILY_ALPHA)
        out["holm_padding_note"] = (
            "没有 p 值的成员按 1.0 计入族规模：看到结果后不许缩小族"
        )
    return out


# --------------------------------------------
# 矿机日志 <-> 全局账本对账
# --------------------------------------------


_NOT_IN_LEDGER_OUTCOMES = (
    "format_invalid", "near_duplicate", "forbidden_revival", "no_idea",
    "llm_error", "spec_gate_rejected",
)


def reconcile_miner_log(
    generations_jsonl: Path | str,
    ledger: GlobalTrialLedger,
) -> dict[str, Any]:
    """账本对账（§11.2 的正确版本：验证，不是二次登记）。

    - 每条 `outcome=evaluated` 的规格必须在账本里有对应 trial_id；
    - `format_invalid` / `near_duplicate` / `no_idea` / `llm_error` /
      `spec_gate_rejected` 必须**不在**账本里（v2.3：N = 进入执行壳的互异规格数）。

    对不上就给 blocker，由调用方拒绝注册--账本是审计制品，对不上账时
    「先注册再说」等于把不可信的 N 喂给后面所有候选的 DSR。
    """
    path = Path(generations_jsonl)
    if not path.exists():
        raise OrchestratorError(f"miner generations log not found: {path}")

    ledger_ids = {e["trial_id"] for e in ledger.entries}
    evaluated: list[str] = []
    missing: list[str] = []
    leaked: list[str] = []
    counts: dict[str, int] = {}

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise OrchestratorError(f"corrupt generations log line: {exc}") from exc
        outcome = str(record.get("outcome") or "unknown")
        counts[outcome] = counts.get(outcome, 0) + 1
        spec = record.get("spec")
        if not isinstance(spec, dict):
            continue
        trial_id = trial_id_for_spec(spec)
        if outcome == "evaluated":
            evaluated.append(trial_id)
            if trial_id not in ledger_ids:
                missing.append(f"{spec.get('spec_id')}:{trial_id}")
        elif outcome in _NOT_IN_LEDGER_OUTCOMES and trial_id in ledger_ids:
            leaked.append(f"{spec.get('spec_id')}:{outcome}:{trial_id}")

    blockers: list[str] = []
    if missing:
        blockers.append(f"LEDGER_RECONCILIATION_MISSING({len(missing)})")
    if leaked:
        blockers.append(f"LEDGER_RECONCILIATION_LEAKED_NON_TRIALS({len(leaked)})")
    return {
        "outcome_counts": dict(sorted(counts.items())),
        "n_evaluated": len(evaluated),
        "n_distinct_evaluated": len(set(evaluated)),
        "missing_from_ledger": missing,
        "non_trials_leaked_into_ledger": leaked,
        "ledger_entries": len(ledger.entries),
        "n_trials_global": ledger.n_trials(),
        "passed": not blockers,
        "blockers": blockers,
    }


# --------------------------------------------
# 形态 A/B 归因与矿机质量前置诊断
# --------------------------------------------


def diagnose_batch(
    miner_report: dict[str, Any],
    *,
    layer3_all_failed: bool | None = None,
) -> dict[str, Any]:
    """批次形态诊断（§4.2 形态 A/B + §12 Q5 矿机质量前置）。

    `layer3_all_failed`：该批层③是否团灭（None = 层③还没判）。
    """
    counts = miner_report.get("counts") or {}
    survivors = list(miner_report.get("survivors") or [])
    pass_rate = miner_report.get("spec_gate_pass_rate")
    deaths: dict[str, int] = dict(miner_report.get("gate_death_distribution") or {})
    evaluated = int(counts.get("evaluated") or 0)

    miner_competent = (
        pass_rate is not None and float(pass_rate) >= MINER_COMPETENCE_MIN_PASS_RATE
    )

    if not miner_competent:
        shape = "miner_incompetent"
        reading = (
            "规格闸通过率低于 80%：先修矿机/宪章，**不得**据此判猎场枯竭"
            "（矿机笨 != 猎场枯竭，评审 Q5）"
        )
    elif survivors and layer3_all_failed:
        shape = "B_layer3_wipeout"
        reading = (
            "层②有产出、层③团灭 -> 回测口径失真（前视/成本/机制叙事）；"
            "复盘路径 = 审执行壳与成本模型，**不是**换猎场"
        )
    elif not survivors and evaluated > 0:
        shape = "A_layer2_zero_output"
        reading = (
            "层②零产出（矿机质量合格）-> 猎场枯竭或数据纵深不足；"
            "复盘路径 = 批次 0 式数据重审计 / 换猎场"
        )
    elif not survivors and evaluated == 0:
        shape = "no_evaluations"
        reading = "本批没有任何规格进入执行壳：先查预算闸/LLM 可用性，不构成形态 A"
    else:
        shape = "survivors_pending_layer3"
        reading = "层②有幸存者，层③尚未判决--形态归因待层③结果"

    # 死因分布启发（§12 Q5）
    hints: list[str] = []
    total_deaths = sum(deaths.values())
    if total_deaths:
        only_gate2 = set(deaths) <= {
            "DEFLATED_SHARPE_BELOW_0.95", "multiple_testing_sample_too_thin",
        }
        if only_gate2:
            hints.append(
                "死因集中在门 2 -> 更像 N 口径问题（试验数膨胀）而非猎场枯竭"
            )
        cost_shuffle = sum(
            n for k, n in deaths.items()
            if k.startswith("edge_over_cost_below") or k.startswith("SHUFFLE_")
        )
        if cost_shuffle / total_deaths >= 0.6:
            hints.append(
                "死因集中在门 1/7（成本厚度/洗牌）-> 更像猎场枯竭本体："
                "毛 edge 盖不住成本、择时与随机不可区分"
            )
        if deaths.get("ORTHOGONALITY_OVERLAP_WITH_REJECTED_FAMILY"):
            hints.append(
                "门 4 出现拦截 -> 矿机在已拒家族邻域换皮，画像/宪章需加强正交性约束"
            )
    return {
        "shape": shape,
        "reading": reading,
        "miner_competent": miner_competent,
        "spec_gate_pass_rate": pass_rate,
        "near_duplicate_rate": miner_report.get("near_duplicate_rate"),
        "tokens_per_evaluated": miner_report.get("tokens_per_evaluated"),
        "n_evaluated": evaluated,
        "n_survivors": len(survivors),
        "gate_death_distribution": dict(sorted(deaths.items())),
        "death_distribution_hints": hints,
    }


def hunting_ground_death_distribution(
    audits: list[dict[str, Any]]
) -> dict[str, dict[str, int]]:
    """模板族（猎场）× 死因分布（§12 小项）：判断是某个猎场枯竭还是全线枯竭。"""
    out: dict[str, dict[str, int]] = {}
    for audit in audits:
        ground = str(audit.get("hunting_ground") or "unknown")
        bucket = out.setdefault(ground, {})
        for blocker in audit.get("blockers") or []:
            key = blocker.split("(", 1)[0]
            bucket[key] = bucket.get(key, 0) + 1
        if not (audit.get("blockers") or []):
            bucket["_survived"] = bucket.get("_survived", 0) + 1
    return {g: dict(sorted(v.items())) for g, v in sorted(out.items())}


# --------------------------------------------
# 批次注册
# --------------------------------------------


@dataclass
class Layer3Member:
    spec_id: str
    trial_id: str
    hunting_ground: str
    symbols: list[str]
    leverage: float
    stop_fraction: float | None
    dsr: float | None
    edge_over_cost_ratio: float | None
    n_events_backtest: int
    forward_days: int
    forward_start: str
    forward_end: str
    window_reason: str
    events_per_day_backtest: float
    episodes_expected: float


@dataclass
class BatchDescriptor:
    batch_id: str
    registered_at: str
    forward_start: str
    members: list[Layer3Member]
    frozen_parameters: dict[str, Any]
    # 机制血统披露（v2.10）：候选猎场与 v1 已死家族的同源关系，逐成员冻结进
    # 描述符。用户裁定「不升级为硬 blocker」的**代价**就是这条必须落在制品里
    # --否则 6 个月后没人记得「这是同一机制的第三次实现」（提案 §17.3）。
    mechanism_lineage: list[dict[str, Any]] = field(default_factory=list)
    ranking_rule: str = RANKING_RULE
    ranking_rule_note: str = RANKING_RULE_NOTE
    schema_version: int = BATCH_SCHEMA_VERSION
    kind: str = "v2_batch_descriptor"
    reconciliation: dict[str, Any] = field(default_factory=dict)
    diagnosis: dict[str, Any] = field(default_factory=dict)
    hunting_ground_deaths: dict[str, Any] = field(default_factory=dict)
    code_commit: str = "uncommitted"
    layer3_judgment_module: str = "quantbox.research.v2_layer3_consistency(v2.11)"
    eligible_for_holdout: bool = False
    eligible_for_promotion: bool = False


def _next_registration_date(today: date) -> date:
    """下一个批次注册日（每月 1 日，§6.4 写死）。"""
    if today.day == REGISTRATION_DAY_OF_MONTH:
        return today
    year, month = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
    return date(year, month, REGISTRATION_DAY_OF_MONTH)


def register_batch(
    audits: list[dict[str, Any]],
    specs_by_id: dict[str, dict[str, Any]],
    *,
    miner_report: dict[str, Any],
    generations_jsonl: Path | str,
    ledger: GlobalTrialLedger,
    registration_date: str,
    frozen_parameters: dict[str, Any],
    code_commit: str = "uncommitted",
    batch_dir: Path | str | None = None,
    layer3_all_failed: bool | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """冻结并落盘一个批次描述符（append-only；同 batch_id 拒绝覆写）。

    fail-closed 检查顺序（任何一条不过都不注册）：
    1. 注册日必须是每月 1 日，且不得是过去的日期（补注册一律拒）；
    2. 账本对账必须通过（矿机日志 <-> 全局账本）；
    3. 成员必须是层②零 blocker 幸存者，且 <= 5 个；
    4. `registered_at <= forward_start`（前瞻窗口不得早于注册时刻；当日注册时
       前瞻窗口从冻结时刻起算，不回溯到 00:00 白捡半天行情）。
    """
    stamp = now or datetime.now(timezone.utc)
    reg_date = date.fromisoformat(registration_date)
    if reg_date.day != REGISTRATION_DAY_OF_MONTH:
        raise OrchestratorError(
            f"registration_date {registration_date} is not the "
            f"{REGISTRATION_DAY_OF_MONTH}st (§6.4 frozen); "
            f"next valid date is {_next_registration_date(reg_date).isoformat()}"
        )
    if reg_date < stamp.date():
        raise OrchestratorError(
            f"registration_date {registration_date} is in the past "
            f"(now {stamp.date().isoformat()}): retro-registration is forbidden"
        )

    reconciliation = reconcile_miner_log(generations_jsonl, ledger)
    if not reconciliation["passed"]:
        raise OrchestratorError(
            "ledger reconciliation failed: "
            f"{reconciliation['blockers']}; refuse to register a batch on an "
            "unreconciled trial count (N feeds every later candidate's DSR)"
        )

    survivors = [a for a in audits if not (a.get("blockers") or [])]
    members_audits = select_layer3_members(survivors)

    registered_at = stamp.isoformat(timespec="seconds")
    # 当日注册时前瞻从冻结时刻起算（取 max），跨日提前注册时从注册日 00:00 起算。
    forward_start = max(
        datetime.combine(reg_date, datetime.min.time(), tzinfo=timezone.utc), stamp
    )
    if stamp > forward_start:  # 不变量守卫（构造上应恒不触发）
        raise OrchestratorError(
            f"registered_at {registered_at} is after forward_start "
            f"{forward_start.isoformat()}: retro-registration is forbidden "
            "(same discipline as A-share hypothesis.py)"
        )

    members: list[Layer3Member] = []
    for audit in members_audits:
        spec_id = str(audit.get("spec_id"))
        spec = specs_by_id.get(spec_id)
        if spec is None:
            raise OrchestratorError(f"spec for {spec_id} not provided; cannot freeze")
        summary = audit.get("backtest_summary") or {}
        n_events = int(summary.get("n_events") or 0)
        window = forward_window_days(spec, n_events)
        entry_rule = spec.get("entry_rule") or {}
        members.append(Layer3Member(
            spec_id=spec_id,
            trial_id=trial_id_for_spec(spec),
            hunting_ground=str(spec.get("hunting_ground")),
            symbols=list(spec.get("symbols") or []),
            leverage=float(entry_rule.get("leverage", 5)),
            stop_fraction=(
                float(entry_rule["stop_fraction"])
                if entry_rule.get("stop_fraction") is not None else None
            ),
            dsr=(audit.get("gate_2_multiple_testing") or {}).get("dsr"),
            edge_over_cost_ratio=summary.get("edge_over_cost_ratio"),
            n_events_backtest=n_events,
            forward_days=window["forward_days"],
            forward_start=forward_start.isoformat(),
            forward_end=(
                forward_start + timedelta(days=window["forward_days"])
            ).isoformat(),
            window_reason=window["reason"],
            events_per_day_backtest=window["events_per_day_backtest"],
            episodes_expected=window["episodes_expected"],
        ))

    lineage = [
        {
            "spec_id": m.spec_id,
            "hunting_ground": m.hunting_ground,
            **v1_mechanism_overlap(m.hunting_ground),
        }
        for m in members
    ]

    descriptor = BatchDescriptor(
        batch_id=reg_date.strftime("%Y%m"),
        registered_at=registered_at,
        forward_start=forward_start.isoformat(),
        members=members,
        frozen_parameters=dict(frozen_parameters),
        mechanism_lineage=lineage,
        reconciliation=reconciliation,
        diagnosis=diagnose_batch(miner_report, layer3_all_failed=layer3_all_failed),
        hunting_ground_deaths=hunting_ground_death_distribution(audits),
        code_commit=code_commit,
    )

    target_dir = Path(batch_dir) if batch_dir is not None else BATCH_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"batch_{descriptor.batch_id}.json"
    if path.exists():
        raise OrchestratorError(
            f"{path} already exists; batch descriptors are append-only "
            "(re-registering a batch after seeing results is forbidden)"
        )
    doc = asdict(descriptor)
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    doc["artifact_path"] = str(path)
    return doc


# --------------------------------------------
# 总止损状态机
# --------------------------------------------


def collect_batch_outcomes(miner_log_root: Path | str) -> list[dict[str, Any]]:
    """扫描挖矿日志，给出每个**真实跑过**的批次的结局摘要（只读，按 batch_id 升序）。

    为什么需要它（v2.13 实测发现的缺口）：总止损原先只数**批次描述符**里 members
    为空的批次，而描述符只由 `register_batch` 写入、注册又要求有零 blocker 的
    幸存者。于是零幸存 -> 不注册 -> 无描述符 -> **状态机根本看不见这一批**，
    「连续 3 批零幸存 -> 暂停」在它本该生效的场景（形态 A 恰恰就是零幸存）里
    永远不会触发。实测批次 1 跑完（3 评估 / 0 幸存）后 `zero_survivor_streak`
    仍为 0，正是这个形态。

    选 `batch_report.json` 作为数据源，而不是新增一份「批次结局制品」：
    它是每个真实批次**必然**落盘的东西，不依赖任何人记得多跑一条命令--
    而「用户某个月忘了跑」正是 §14.5 问题 5 已经担心过的失效模式。
    只读耦合，与 `reconcile_miner_log` 读 generations.jsonl 是同一层耦合。
    """
    root = Path(miner_log_root)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for report_path in sorted(root.glob("batch_*/batch_report.json")):
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise OrchestratorError(
                f"批次报告不可读，拒绝给出总止损判定: {report_path} ({exc})"
            ) from exc
        if rep.get("dry_run"):
            continue  # 试运转不是批次（它连账本都没碰）
        pass_rate = rep.get("spec_gate_pass_rate")
        counts = rep.get("counts") or {}
        out.append({
            "batch_id": rep.get("batch_id"),
            "evaluated": int(counts.get("evaluated") or 0),
            "n_survivors": len(rep.get("survivors") or []),
            "spec_gate_pass_rate": pass_rate,
            # 零评估批次的归因输入（§26.5 评审问题 2）：端点故障与满批 no_idea
            # 都表现为 evaluated == 0，但处理动作完全不同（前者修端点，后者修
            # 宪章/换猎场）。counts 里这两个键由 run_batch 初始化恒存在；旧制品
            # 缺键时按 0 处理（.get 的默认），归因落到 unknown。
            "llm_errors": int(counts.get("llm_error") or 0),
            "no_ideas": int(counts.get("no_idea") or 0),
            # `pass_rate` 缺失 -> **不可测量**（None），不是「不合格」（False）。
            # v2.19 实测：端点故障批次（0 次生成成功）的 pass_rate 是 null，
            # 原写法把它判成 miner_incompetent--而它根本没产出任何规格可供评价。
            # 「没测到」与「测到了但不合格」在诊断里是两件事，不能长得一样。
            "miner_competent": (
                None if pass_rate is None
                else float(pass_rate) >= MINER_COMPETENCE_MIN_PASS_RATE
            ),
            "report_path": str(report_path),
        })
    return sorted(out, key=lambda o: str(o.get("batch_id")))


def program_status(
    batches: list[dict[str, Any]],
    *,
    program_start: str,
    today: str,
    outcomes: list[dict[str, Any]] | None = None,
    user_conclusion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """总止损（§4.2/§4.3）：连续 3 批零幸存 -> 暂停；6 个月无层④ -> 收官。

    `batches` 按 batch_id 升序的批次描述符（可含层③结果字段
    `layer4_entrants`）--用于层④判定，因为只有注册过的批次才可能有层④成员。
    `outcomes` 是**所有跑过的批次**的结局摘要（`collect_batch_outcomes`），
    零幸存连击必须数它：只数描述符会漏掉全部零幸存批次（见
    `collect_batch_outcomes` 的说明）。

    不传 `outcomes` 时退回旧口径，但会在返回值里把
    `streak_source="descriptors_only_degraded"` 明说出来--宁可声明降级，
    不要静默给一个「连击 0」的假安全结论。

    本函数只读、只判定，不自动执行任何动作（`automatic_action=false` 是全程纪律）。
    """
    ordered = sorted(batches, key=lambda b: str(b.get("batch_id")))

    if outcomes is None:
        streak_source = "descriptors_only_degraded"
        streak_input: list[dict[str, Any]] = [
            {
                "batch_id": b.get("batch_id"),
                "n_survivors": len(b.get("members") or []),
                "miner_competent": None,
            }
            for b in ordered
        ]
    else:
        streak_source = "batch_outcomes"
        streak_input = sorted(outcomes, key=lambda o: str(o.get("batch_id")))

    # **零评估的批次不构成一次「零幸存」**（v2.18 实测逼出来的）。
    #
    # 连击的语义是「候选被评估后无人生还」= 形态 A（猎场枯竭）的证据。而一个
    # `evaluated == 0` 的批次里**没有任何候选被任何一道门评价过**，它是关于端点/
    # 矿机的证据，不是关于猎场的。实测踩到：批次 6 的模型在跑批中途被卸载，
    # 5 次连续 `llm_error` 触发熔断、`evaluated=0` / `survivors=[]` 落盘，
    # 若照旧计入就会把连击从 5 推到 6——用一次断网去满足「连续 3 批零幸存」这个
    # 本该由猎场触发的条款。这与 v2.16 「崩溃不是判决」是同一条纪律。
    #
    # 反方向的边界：`no_idea` 满批也会让 `evaluated == 0`，那同样不该计入连击
    # （它是关于矿机/宪章的信号，程序另有 `no_idea` 计数与 `spec_gate_pass_rate`
    # 去承接）。所以**连击豁免**的判据就取 `evaluated == 0`，不细分原因。
    #
    # 但披露层要细分（§26.5 评审问题 2 落地）：端点故障该去修端点，满批 no_idea
    # 该去修宪章/换猎场，两者在 `batches_without_evaluations` 里长得一样的话，
    # 归因只能靠人翻批次报告。规则：`llm_errors > 0` -> endpoint_failure（端点
    # 挂了连 no_idea 都产不出来，两者并见时归端点）；否则 `no_ideas > 0` ->
    # miner_no_idea；否则 unknown（旧制品没有这两个字段）。
    #
    # 豁免不静默：`batches_without_evaluations` 进返回值。长期非空 = 有批次一直
    # 跑不出候选，那本身是要处理的问题，只是不该由总止损来处理。
    def _no_eval_reason(item: dict[str, Any]) -> str:
        if int(item.get("llm_errors") or 0) > 0:
            return "endpoint_failure"
        if int(item.get("no_ideas") or 0) > 0:
            return "miner_no_idea"
        return "unknown"

    no_eval_outcomes = [
        {
            "batch_id": str(i.get("batch_id")),
            "reason": _no_eval_reason(i),
        }
        for i in streak_input
        if i.get("evaluated") is not None and int(i.get("evaluated") or 0) == 0
    ]
    streak_countable = [
        i for i in streak_input
        if i.get("evaluated") is None or int(i.get("evaluated") or 0) > 0
    ]

    zero_streak = 0
    zero_ids: list[str] = []
    for item in reversed(streak_countable):
        if int(item.get("n_survivors") or 0) == 0:
            zero_streak += 1
            zero_ids.append(str(item.get("batch_id")))
        else:
            break
    zero_ids.reverse()
    incompetent_ids = [
        str(i.get("batch_id")) for i in streak_input if i.get("miner_competent") is False
    ]

    any_layer4 = any(batch.get("layer4_entrants") for batch in ordered)
    start = date.fromisoformat(program_start)
    now = date.fromisoformat(today)
    months_elapsed = (now.year - start.year) * 12 + (now.month - start.month)

    status = "running"
    reasons: list[str] = []
    required: list[str] = []
    if zero_streak >= ZERO_SURVIVOR_BATCHES_TO_PAUSE:
        status = "paused"
        reasons.append(
            f"连续 {zero_streak} 批零幸存 >= {ZERO_SURVIVOR_BATCHES_TO_PAUSE}（§4.2）"
        )
        required.append(
            "先出形态 A/B 复盘诊断报告再决定去向；禁止跳过诊断直接换猎场"
        )
    if months_elapsed >= MONTHS_WITHOUT_LAYER4_TO_CONCLUDE and not any_layer4:
        status = "concluded"
        reasons.append(
            f"{months_elapsed} 个月无任何层④候选 >= "
            f"{MONTHS_WITHOUT_LAYER4_TO_CONCLUDE}（§4.3）"
        )
        required.append("数据归档（data-archive）；crypto 采集去留由用户决定")

    # §36.7：用户裁定收官此前只存在于文档，没有制品级表达。可选标记制品
    # （reports/v2_batches/program_conclusion.json）在场时，状态机如实转
    # concluded 并回显日期——收官是用户的正式裁定，不是本函数的推断。
    program_concluded_at: str | None = None
    if user_conclusion and user_conclusion.get("program_concluded_at"):
        program_concluded_at = str(user_conclusion["program_concluded_at"])
        status = "concluded"
        reasons.append(f"用户裁定正式收官（{program_concluded_at}，提案 §36）")

    return {
        "program_concluded_at": program_concluded_at,
        "status": status,
        "n_batches": len(ordered),
        "n_batches_registered": len(ordered),
        # 跑过的批次数与注册过的批次数之差，正是原先对状态机不可见的那部分
        "n_batches_run": len(streak_input) if outcomes is not None else None,
        "zero_survivor_streak": zero_streak,
        "zero_survivor_batch_ids": zero_ids,
        # 零评估批次：不计入连击，但必须可见（端点故障 / 满批 no_idea 都会落在
        # 这里，`reason` 给出初步归因；判定规则见上方的豁免注释）
        "batches_without_evaluations": no_eval_outcomes,
        "streak_source": streak_source,
        # §14.5 问题 3 仍未裁定（矿机不合格的批次该不该计入连击）。当前口径：
        # 照样计入，只把身份暴露出来供人类诊断区分，不自行改规则。
        "miner_incompetent_batch_ids": incompetent_ids,
        "months_elapsed": months_elapsed,
        "any_layer4_candidate": any_layer4,
        "reasons": reasons,
        "required_next_actions": required,
        "automatic_action": False,
        "conclusion_semantics": (
            "收官 = 在本数据/成本/门槛下未获足够证据，**不等于**证明没有 edge"
            "（阴性与漏检不可区分，§7）"
        ),
    }


# --------------------------------------------
# 层③判决：显式未建（fail-closed，不给假判决）
# --------------------------------------------


def judge_layer3(
    spec: dict[str, Any],
    *,
    member: dict[str, Any],
    registration_as_of: str,
    now_as_of: str,
    now: datetime | None = None,
    config: Any | None = None,
) -> dict[str, Any]:
    """层③一致性判决（v2.11 建成，实现在 `v2_layer3_consistency`）。

    前瞻观测复用 **v2 执行壳本身**：回测侧用注册时冻结的 `as_of` 重跑
    （逐位一致、同 trial_id、不膨胀 N），前瞻侧把窗口换成
    `[forward_start, forward_end]`、`as_of` 换成当下。原设计说的
    「synthetic-only 执行器」经核查只接受内存 fixture、不能产出前瞻观测
    （见 `v2_layer3_consistency` 模块 docstring）。
    """
    import copy

    from quantbox.research.v2_execution_shell import (
        prepare_backtest_inputs,
        run_backtest,
    )
    from quantbox.research.v2_layer3_consistency import (
        daily_regime_vol,
        judge_layer3_member,
        verdict_to_audit_dict,
    )

    backtest_prepared = prepare_backtest_inputs(spec, as_of=registration_as_of)
    backtest_result, _ = run_backtest(
        spec, as_of=registration_as_of, prepared=backtest_prepared
    )

    forward_spec = copy.deepcopy(spec)
    forward_spec["backtest_window"] = {
        "start": str(member["forward_start"])[:10],
        "end": str(member["forward_end"])[:10],
    }
    forward_prepared = prepare_backtest_inputs(forward_spec, as_of=now_as_of)
    forward_result, _ = run_backtest(
        forward_spec, as_of=now_as_of, prepared=forward_prepared
    )

    window = spec["backtest_window"]
    backtest_days = max(
        (
            date.fromisoformat(str(window["end"])[:10])
            - date.fromisoformat(str(window["start"])[:10])
        ).days,
        1,
    )
    verdict = judge_layer3_member(
        spec_id=str(member["spec_id"]),
        backtest_per_event=backtest_result.per_event,
        forward_per_event=forward_result.per_event,
        regime_vol=daily_regime_vol(
            {**backtest_prepared.symbol_data, **forward_prepared.symbol_data}
        ),
        forward_start=str(member["forward_start"]),
        forward_end=str(member["forward_end"]),
        backtest_days=backtest_days,
        now=now,
        config=config,
    )
    return verdict_to_audit_dict(verdict)
