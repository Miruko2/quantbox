# -*- coding: utf-8 -*-
"""全局试验计数器 + Deflated Sharpe / PBO（提案 §1 + §2.2 门 2，v2.3 修订）。

单一全局试验计数器（防放水）：

- 种子历史 = **8**（v2.4 重审：4 次独立 look（look_001~004，4 个被拒家族
  是其产物、不另计；旧「+16 家族」无可审计实体，废除）+ 4 个 v1 回放探索，
  见下方 SEED_* 常量与提案 §12.1）；
- **N 的定义（v2.3 修订，评审第三轮 Q4 采纳）**：N = **进入执行壳的互异
  规格数**。多重检验负担来自「产生绩效估计并参与 keep/drop 选择」的评估--
  格式非法被规格闸拒掉的（未产生任何绩效估计，矿机只学到 schema 长什么样）
  与矿机评估前的自我丢弃（只用自己的先验，未碰市场数据）都不构成选择通道，
  不计 N。矿机内部丢弃照记 v2_miner_log（jsonl，审计可见），但不进账本。
  原冻结文本「生成即试验」（含内部丢弃）按本修订向实现看齐，留痕见提案 §12。
- trial_id = 规格实质内容（剔除 created_at 等易变字段）的 SHA-256 前缀：
  同一规格重复评估不膨胀 N（重复运行不是新试验），改参数就是新 trial_id
  （每一次参数评估都算钱--这正是多重检验的代价）。

Deflated Sharpe Ratio（Bailey & Lopez de Prado）：在 N 次试验、T 个观测、
偏度/峰度修正下，观测 SR 超过「N 次试验下的期望最大 SR」的概率。
PBO（CSCV 组合对称交叉验证）：把各试验的收益切成 S 块，穷举 IS/OOS 组合，
「IS 最优试验在 OOS 落入下半区」的频率。单候选评估没有试验矩阵，
PBO 记 not_applicable；矿机网格（④）落地后自动可用。

阈值（用户确认冻结 2026-08-14，提案 §6.8）：DSR >= 0.95，PBO <= 0.5。
本模块不联网；账本落盘由调用方显式触发（record_trial=True）。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from quantbox.paths import REPORTS_DIR
from quantbox.research.v2_ledger_integrity import (
    append_witness,
    check_witness_prefix,
    load_witness,
)

EULER_GAMMA = 0.5772156649015329
# 种子历史（v2.4 重审，每一条可审计实体；评审第三轮 Q4 触发的盘点）：
# - look 台账 8 条中 4 条为独立 look（look_001~004），3 条 audit + 1 条
#   invalidation 是同一事件的复查，不产生新选择 -> 计 4；
# - rejection_ledger 的 4 个被拒家族（atr_trailing/sectional_momentum/
#   funding_carry/reversal）恰为 look_001~004 的产物，与 look 重叠，不另计
#   （原「+16 家族」无可查证实体出处，废除）；
# - v1 回放探索制品 4 个（replay×1 + filter×3，评审 Q4 裁定）-> 计 4。
SEED_PRIOR_LOOKS = 4
SEED_V1_REPLAY_EXPLORATIONS = 4
# v2.9 增补（2026-08-16，主会话自查：为「扩模板库」盘点历史家族时发现）：
# reports/experiments/ 下有 **29 个 crypto 单币 1h 家族**的完整可审计制品对
# （`*_prereg.json` 冻结参数 + `*_train_probe.json` 判决与绩效指标）：
#   23 个 swing-*（swing-a..w，BTC 1h 波段族：趋势动量/RSI 背离/波动压缩突破/
#   ATR 追踪/量能确认/美盘时段突破/均值回归 ... 全部 verdict=reject）
#   + 6 个 ref6*（BTC funding/basis 族：funding sign carry / funding 符号持续
#   持有 / funding 极端反转 / basis 极端反转 = reject；basis 动量不对称 /
#   basis 联合反转 = needs_validation）。
# 这些**恰好符合本账本自己的计数规则**：同一语料、产生了绩效估计、且结果直接
# 影响了 v2 的猎场优先级（提案 §2.1「明确降权纯价格动量类--v1 已在此猎场全军
# 覆没」就是它们的结论）。原种子 8 把它们整体漏掉了。
# 提案 §12 Q4 当时要求「评审若坚持更大数字需给出具体制品清单」--清单在此，
# 且是主会话自查给出的，不是评审施压。方向保守（N 变大 = 门槛更严）。
# 注：`ref1_event_ml_veto` 是 A 股侧事件 ML 制品，不计入 crypto 的 N
# （跨市场是否合并计数仍是 §9.5 问题 4，未裁定，留白优于自作主张）。
SEED_V1_SINGLE_COIN_FAMILIES = 29
# v2.10 第二批盘点（2026-08-16，用户要求「继续挖」）：
# ① `reports/experiments/exp_*.json` 里有 **6 个 crypto harness 实验**
#    （donchian top8 4h ×2 / regime_adaptive top8 4h ×2 / 同 1d ×2，
#    `config.kind=crypto_strategy`），每个都带 `split_results` 完整绩效
#    （sharpe/total_return/max_drawdown/num_trades/liquidations/funding_paid）
#    与自己的 `n_trials_so_far` 计数器。其中 1 个 verdict=reject、5 个 n/a
#    （split=train 不做晋级判定）--**n/a 也产生了绩效估计并决定了要不要继续**，
#    按计数规则同样计入。剩余 20 个 exp_* 是 A 股 screener/ml，不计入（同 ref1）。
SEED_V1_CRYPTO_HARNESS_EXPERIMENTS = 6
# ② X5.2/X5.3a 的 4h/1d 只读诊断：crypto_rejection_ledger 的
#    `x5_2_x5_3a_combination_reconstruction` 明文写着「DSR/多重检验或最终研究
#    报告必须把这些只读诊断也视为已观察过的假设空间，不能因其旧名为只读诊断
#    而从试验次数中删除」，并给出保守下界「至少 8 个组合已查看」。
#    账本自己下的命令，之前却没进种子--现按其保守下界计 8。
#    **已知残余低估**：真实组合数不可重建（临时脚本未提交，U2 已结案
#    「精确数未知本身就是审计结论」），不靠猜补齐。
SEED_X5_READONLY_DIAGNOSTICS = 8
SEED_TRIAL_COUNT = (
    SEED_PRIOR_LOOKS
    + SEED_V1_REPLAY_EXPLORATIONS
    + SEED_V1_SINGLE_COIN_FAMILIES
    + SEED_V1_CRYPTO_HARNESS_EXPERIMENTS
    + SEED_X5_READONLY_DIAGNOSTICS
)  # = 51
# 计数规则（提案 §12）：使用同一语料且结果影响候选生成/筛选、并产生了
# 绩效估计的历史分析计入 N；纯复查/审计不重复计。
#
# **跨市场口径裁定（v2.11，2026-08-16，用户授权按主会话建议定案）**：
# A 股侧试验（20 个 exp_* screener/ml + ref1_event_ml_veto + screener/ml 配置）
# **不并入 crypto 的 N**，crypto 侧也不并入 A 股。理由：多重检验校正的对象是
# 「在**同一个假设空间**里挑最好的那个」带来的选择偏差。A 股 screener 与 crypto
# 永续策略用的是不同语料、不同信号族、不同执行口径，两边的试验不构成彼此的
# 选择通道--合并只会让一条线的实验凭空抬高另一条线的门槛，没有统计依据。
# 代价也说清：如果未来出现**跨市场共用**的信号族（例如同一套 regime 择时同时
# 用在两个市场），那一族必须按同一个 N 计数，本裁定不覆盖那种情况。
# 这关闭了 §9.5 问题 4（自 v2.1 悬空至今，最后一个未定的计数口径）。
CROSS_MARKET_POOLING = False

DEFAULT_LEDGER_PATH = REPORTS_DIR / "v2_global_trial_ledger.json"

# 新建账本写入的 schema 版本。一次性迁移脚本可以把制品抬到更高版本（真实账本
# 现为 v5：种子二次盘点 + 制品清单字段），`record()` 取 max **永不下调**。
LEDGER_SCHEMA_VERSION = 4


class TrialLedgerError(RuntimeError):
    """账本读写/登记违反硬约束。fail-closed。"""


@dataclass(frozen=True)
class MultipleTestingConfig:
    # 阈值冻结（2026-08-14 用户确认，提案 §6.8）：修改须开新版本留痕
    dsr_threshold: float = 0.95
    pbo_threshold: float = 0.5
    min_events_for_dsr: int = 20


# --------------------------------------------
# Deflated Sharpe Ratio
# --------------------------------------------


def _expected_max_of_n_normals(n_trials: int) -> float:
    """N 次独立标准正态试验的期望最大值（Euler-Mascheroni 近似）。"""
    if n_trials < 2:
        return 0.0
    nd = NormalDist()
    return (
        (1.0 - EULER_GAMMA) * nd.inv_cdf(1.0 - 1.0 / n_trials)
        + EULER_GAMMA * nd.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    )


def deflated_sharpe(
    returns: list[float] | np.ndarray,
    *,
    n_trials: int,
    config: MultipleTestingConfig | None = None,
) -> dict[str, Any]:
    """观测 SR 对「N 次试验期望最大 SR」的单侧概率。

    DSR = Phi( (SR - SR0) * sqrt(T-1) / sqrt(1 - g3*SR + (g4-1)/4 * SR^2) )，
    SR0 = E[max of N standard normals] / sqrt(T-1)。样本 <20 或零方差 ->
    fail-closed（样本太薄不配做多重检验校正）。
    """
    config = config or MultipleTestingConfig()
    x = np.asarray(list(returns), dtype=float)
    t_obs = len(x)
    if n_trials < 1:
        raise TrialLedgerError("n_trials must be >= 1")
    if t_obs < config.min_events_for_dsr:
        return {
            "n_events": int(t_obs),
            "n_trials": n_trials,
            "observed_sr": None,
            "sr0_threshold": None,
            "dsr": None,
            "dsr_threshold": config.dsr_threshold,
            "passed": False,
            "blocker": f"multiple_testing_sample_too_thin({t_obs}_events)",
        }
    sigma = float(x.std(ddof=1))
    if sigma <= 0:
        return {
            "n_events": int(t_obs),
            "n_trials": n_trials,
            "observed_sr": None,
            "sr0_threshold": None,
            "dsr": None,
            "dsr_threshold": config.dsr_threshold,
            "passed": False,
            "blocker": "multiple_testing_degenerate_zero_variance",
        }

    mu = float(x.mean())
    sr = mu / sigma
    dev = x - mu
    skew = float((dev ** 3).mean() / sigma ** 3)
    kurt = float((dev ** 4).mean() / sigma ** 4)

    sr0 = _expected_max_of_n_normals(n_trials) / math.sqrt(t_obs - 1)
    denom = math.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr, 1e-12))
    dsr = NormalDist().cdf((sr - sr0) * math.sqrt(t_obs - 1) / denom)
    passed = dsr >= config.dsr_threshold
    return {
        "n_events": int(t_obs),
        "n_trials": n_trials,
        "observed_sr": round(sr, 6),
        "skew": round(skew, 6),
        "kurtosis": round(kurt, 6),
        "sr0_threshold": round(sr0, 6),
        "dsr": round(dsr, 6),
        "dsr_threshold": config.dsr_threshold,
        "passed": passed,
        "blocker": None if passed else f"DEFLATED_SHARPE_BELOW_{config.dsr_threshold}({dsr:.3f})",
    }


# --------------------------------------------
# PBO（CSCV）
# --------------------------------------------


def cscv_pbo(
    trials_returns: np.ndarray,
    *,
    n_partitions: int = 4,
    config: MultipleTestingConfig | None = None,
) -> dict[str, Any]:
    """组合对称交叉验证 PBO（Lopez de Prado）。

    ``trials_returns``：形状 (n_trials, n_obs) 的收益矩阵（每试验一行，
    时间对齐）。PBO = 「IS 最优试验在 OOS 收益中落入下半区」的组合频率。
    """
    config = config or MultipleTestingConfig()
    m = np.atleast_2d(np.asarray(trials_returns, dtype=float))
    n_trials, n_obs = m.shape
    if n_trials < 2:
        raise TrialLedgerError("PBO needs >= 2 trials (a trials matrix, e.g. miner grid)")
    if n_partitions < 2 or n_partitions % 2 != 0:
        raise TrialLedgerError("n_partitions must be even and >= 2")
    if n_obs < n_partitions * 10:
        raise TrialLedgerError(
            f"n_obs {n_obs} too short for {n_partitions} partitions"
        )

    def _sr(row: np.ndarray) -> float:
        s = row.std(ddof=1)
        return float(row.mean() / s) if s > 0 else 0.0

    blocks = np.array_split(np.arange(n_obs), n_partitions)
    combos = list(combinations(range(n_partitions), n_partitions // 2))
    below = 0
    for is_sel in combos:
        is_idx = np.concatenate([blocks[i] for i in is_sel])
        oos_idx = np.concatenate([blocks[i] for i in range(n_partitions) if i not in is_sel])
        sr_is = np.array([_sr(m[i, is_idx]) for i in range(n_trials)])
        sr_oos = np.array([_sr(m[i, oos_idx]) for i in range(n_trials)])
        best = int(np.argmax(sr_is))
        omega = float(np.sum(sr_oos < sr_oos[best]) / (n_trials - 1))
        if omega < 0.5:
            below += 1

    pbo = below / len(combos)
    passed = pbo <= config.pbo_threshold
    return {
        "pbo": round(pbo, 6),
        "pbo_threshold": config.pbo_threshold,
        "n_partitions": n_partitions,
        "n_combinations": len(combos),
        "n_trials_matrix": n_trials,
        "passed": passed,
        "blocker": None if passed else f"PBO_ABOVE_{config.pbo_threshold}({pbo:.3f})",
    }


# --------------------------------------------
# 全局试验账本
# --------------------------------------------


_SPEC_SUBSTANTIVE_FIELDS = (
    "spec_id",
    "hunting_ground",
    "symbols",
    "entry_rule",
    "exit_rule",
    "cost_assumption",
    "backtest_window",
)
# Keys hashed only when present (see trial_id_for_spec); never add them to the tuple above.
_SPEC_OPTIONAL_SUBSTANTIVE_FIELDS = ("significance_policy",)


def mechanism_check_identity(spec: dict[str, Any]) -> dict[str, Any]:
    """机制声明中**可执行**的那部分（v2.13 起进 trial_id 实质哈希）。

    为什么必须进哈希：门 6 形状 2/3/4 落地后，`falsifiable_prediction.parameters`
    成了一片真实的参数空间（条件变量 x 阈值档）。它若不进 trial_id，同一套
    入场/出场/币集/窗口换个条件变量就还是同一个 trial_id -> 账本幂等吞掉 ->
    **免费重试到门 6 通过为止**。那是一条不计 N 的钓鱼通道，正是本程序要防的东西。

    为什么只取 check_method + parameters，**不取 statement**：statement 是自由
    叙事，改一句措辞不改变任何一次检验，若进哈希就会因为润色文字而 N+1（把
    审计负担错记成搜索成本，方向反了）。同一纪律见 orthogonality_claim--
    叙事字段不进实质哈希。
    """
    fp = spec.get("falsifiable_prediction") or {}
    return {
        "check_method": fp.get("check_method"),
        "parameters": fp.get("parameters"),
    }


def trial_id_for_spec(spec: dict[str, Any]) -> str:
    """规格实质内容的稳定哈希（剔除 created_at 等易变字段）。

    同一规格重复运行 -> 同一 trial_id -> 不膨胀 N（重复运行不是新试验）；
    改任何实质参数 -> 新 trial_id -> N+1（每次参数评估都是一次试验）。
    实质参数包含**可执行的机制声明**（见 `mechanism_check_identity`）：
    同一条交易规则配不同的机制假设是两次不同的检验，各计一次 N。
    """
    canonical = {k: spec.get(k) for k in _SPEC_SUBSTANTIVE_FIELDS}
    canonical["mechanism_check"] = mechanism_check_identity(spec)
    # 可选实质字段（2026-09-28）：**只在出现时**进哈希。无条件 `spec.get` 会把 None
    # 写进每一个旧规格的规范 JSON、改掉全部历史 trial_id；条件加入则旧 id 逐位不变，
    # 而「同一规则 + 新的显著性政策」得到新 id、另计一次 N（不是免费重跑）。
    for key in _SPEC_OPTIONAL_SUBSTANTIVE_FIELDS:
        if key in spec:
            canonical[key] = spec[key]
    blob = json.dumps(canonical, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def is_near_duplicate(
    spec: dict[str, Any],
    existing_specs: list[dict[str, Any]],
    *,
    numeric_rel_tol: float = 0.10,
) -> tuple[bool, str | None]:
    """提交前确定性相似检查（评审第三轮 Q3 采纳）：评估前的拒绝不碰 N。

    近重复定义（容差 10% 冻结，改动须留痕）：同 hunting_ground + 同 symbols
    集合 + 同回测窗口 + entry_rule 数值参数全部在相对容差内 + data_inputs
    相同。命中 -> 打回矿机重提：未进执行壳、不计 N、零试验成本。
    trial_id 只挡精确重提，本函数挡「换皮近重复」（改参数 ±10% 内的新试验）。
    不做 LLM 新颖度评分--不可审计，与 check_method 收闭集同一纪律。

    **本函数刻意对机制声明「视而不见」**（v2.13 决定，与 trial_id 相反）：
    同一条交易规则换一个 `falsifiable_prediction` 重提**仍然算近重复，打回**。
    理由是门 6 自身没有多重检验校正--形状 2/3/4 落地后可声明的组合是
    3 变量 x 3 档位 x 3 形状 ≈ 27 个故事，α=0.05 下「至少一个偶然通过」约 75%。
    若允许同规则换故事重提，就是拿 27 张彩票去刮门 6，而 DSR 只校正绩效统计量、
    管不到门 6 的通过率，整道门会被架空。
    代价如实记下：某个只死在门 6 的候选，无法靠「换个更对的机制声明」再来一次
    （要另提一个参数差异 >10% 的真新规格）。这是有意的取舍--门 6 的完整性优先于
    单个候选的复活机会，与「叙事不是证据」同一立场。
    """
    for other in existing_specs:
        if spec.get("hunting_ground") != other.get("hunting_ground"):
            continue
        if set(spec.get("symbols") or []) != set(other.get("symbols") or []):
            continue
        if spec.get("backtest_window") != other.get("backtest_window"):
            continue
        er_new = spec.get("entry_rule") or {}
        er_old = other.get("entry_rule") or {}
        if er_new.get("data_inputs") != er_old.get("data_inputs"):
            continue
        keys_new = {k for k, v in er_new.items() if isinstance(v, (int, float))}
        keys_old = {k for k, v in er_old.items() if isinstance(v, (int, float))}
        if keys_new != keys_old:
            continue  # 参数形状不同 = 不同模板用法，不是近重复
        if all(
            abs(float(er_new[k]) - float(er_old[k]))
            <= numeric_rel_tol * max(abs(float(er_old[k])), 1e-9)
            for k in keys_new
        ):
            return True, other.get("spec_id")
    return False, None


# 复活锁的参数形状口径（v2.16）。
#
# `stop_fraction` **整个排除**（v2.15 实测漏口）：把一个已判死的规格去掉止损声明
# （或加上）再提一次，数值键集就变了 -> 形状不匹配 -> 复活锁放行 -> 又烧一次 N。
# 实测抓到：同币集、同 72h、同 3 腿，只把 stop 从 1.0 改成 None、窗口末端挪 1 天，
# 结果逐位相同（止损从未触发）却被当成新试验。依据是 rejection_ledger 冻结原话：
# 不得靠**改符号/加止损**复活已死家族。
#
# **v2.16 补上的一类**：v2.15 只点修了 `stop_fraction` 这一个实例，而漏口的成因
# 是「可省略 + 有默认值」的数值字段——**写出来还是省略会改变键集**。`leverage`
# 有同样的性质（默认 5x），实测批次 3 的规格写 `leverage: null`、批次 4 写
# `leverage: 5`，于是「省略 leverage 重提」是另一条免费通道。所以这里不再逐个
# 排除，而是**先把可选数值补成生效值**再比形状：只要生效参数相同，写法差异
# （省略 / 显式写默认值 / 写 null）就不构成新方向。
#
# 注意这只影响**复活锁**（已判死的邻域）。止损在位与裸奔是两种真实不同的策略，
# 对**尚未判死**的规格仍各自可提（近重复检查按同窗口口径管那一侧）。
_REVIVAL_SHAPE_EXCLUDED = frozenset({"stop_fraction"})
# 与 `v2_execution_shell.BacktestConfig` 的默认值一致；不 import 是为了让账本
# 保持零依赖（有测试钉住两者相等，漂移会硬失败）。
_REVIVAL_EFFECTIVE_DEFAULTS: dict[str, float] = {"leverage": 5.0}


def _revival_shape(er: dict[str, Any]) -> dict[str, float]:
    """entry_rule -> 复活锁比较用的生效数值参数（补默认、去 stop、去 None）。"""
    shape = {
        k: float(v) for k, v in er.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
        and k not in _REVIVAL_SHAPE_EXCLUDED
    }
    for k, default in _REVIVAL_EFFECTIVE_DEFAULTS.items():
        if k not in _REVIVAL_SHAPE_EXCLUDED:
            shape.setdefault(k, default)
    return shape


def _same_parameter_neighbourhood(
    spec: dict[str, Any], other: dict[str, Any], numeric_rel_tol: float
) -> bool:
    """同猎场 + 同币集 + 同**生效**数值参数形状 + 数值全在容差内（**不看窗口**）。"""
    if spec.get("hunting_ground") != other.get("hunting_ground"):
        return False
    if set(spec.get("symbols") or []) != set(other.get("symbols") or []):
        return False
    er_new = spec.get("entry_rule") or {}
    er_old = other.get("entry_rule") or {}
    if er_new.get("data_inputs") != er_old.get("data_inputs"):
        return False
    keys_new, keys_old = _revival_shape(er_new), _revival_shape(er_old)
    if set(keys_new) != set(keys_old) or not keys_new:
        return False
    return all(
        abs(keys_new[k] - keys_old[k])
        <= numeric_rel_tol * max(abs(keys_old[k]), 1e-9)
        for k in keys_new
    )


def is_forbidden_revival(
    spec: dict[str, Any],
    dead_specs: list[dict[str, Any]],
    *,
    numeric_rel_tol: float = 0.10,
) -> tuple[bool, str | None]:
    """跨批次复活锁：**已死**参数邻域不许换个回测窗口再来一次。

    与 `is_near_duplicate` 的分工（两者都在评估前拒绝，都不碰 N）：

    - `is_near_duplicate` 要求**同回测窗口**--挡的是同一批/跨批次的换皮重提；
    - 本函数**不看回测窗口**，但只对**已被判死**的先前规格生效--挡的是
      「参数不动、窗口挪一挪再试一次」。

    为什么对死掉的规格要窗口无关地拦：这正是 crypto_rejection_ledger 对 4 个
    v1 家族写死的 `forbidden_revivals` 模式（原文含「换时间段/窗口」「改参数」
    「加止损复活」）。同一个纪律没有理由只适用于 v1 家族而不适用于 v2 自己
    上个月刚判死的候选--否则「换窗口重试」就是一条免费的捞针通道：每次都是
    合法的新 trial_id（N+1），但捞的是同一根针。

    幸存者不受本锁约束：对通过层②的规格换窗口复测是正当的稳健性检验
    （仍计 N，由门 2 的 DSR 承担代价）。
    """
    for other in dead_specs:
        if _same_parameter_neighbourhood(spec, other, numeric_rel_tol):
            return True, other.get("spec_id")
    return False, None


@dataclass
class GlobalTrialLedger:
    path: Path = DEFAULT_LEDGER_PATH
    entries: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # 直接构造时 path 可能是 str（load() 路径已转，但构造器路径没有）--
        # 统一归一化，record() 才能安全用 .parent.mkdir
        if not isinstance(self.path, Path):
            self.path = Path(self.path)

    @classmethod
    def load(cls, path: Path | str | None = None) -> GlobalTrialLedger:
        path = Path(path) if path is not None else DEFAULT_LEDGER_PATH
        if not path.exists():
            return cls(path=path, entries=[])
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TrialLedgerError(f"trial ledger unreadable: {exc}") from exc
        if doc.get("kind") != "v2_global_trial_ledger":
            raise TrialLedgerError(f"{path} is not a v2 global trial ledger")
        return cls(path=path, entries=list(doc.get("entries") or []))

    def n_trials(self) -> int:
        """全局试验数 N：种子历史 + 已登记条目。批次账本只是视图，不单列。"""
        return SEED_TRIAL_COUNT + len(self.entries)

    def record(
        self,
        spec: dict[str, Any],
        *,
        source: str,
        stats: dict[str, Any],
        blockers: list[str],
    ) -> str:
        """登记一次试验（append-only；同一 trial_id 幂等跳过）。

        source ∈ {layer2, manual, miner, batch}--都是「进入了执行壳」的口径
        （v2.3 修订）。矿机内部丢弃/格式非法不进账本：它们没有产生绩效
        估计、不构成对市场的选择通道；审计轨迹在 v2_miner_log（jsonl）。
        """
        if source not in {"layer2", "manual", "miner", "batch"}:
            raise TrialLedgerError(f"unknown trial source {source!r}")
        trial_id = trial_id_for_spec(spec)
        if any(e["trial_id"] == trial_id for e in self.entries):
            return trial_id  # 幂等：重复运行不是新试验
        entry = {
            "trial_id": trial_id,
            "spec_id": spec.get("spec_id"),
            "source": source,
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stats": dict(stats),
            "blockers": list(blockers),
        }
        self.entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # 写盘前先读回制品自身携带的、**代码不产生**的内容（v2.13 事故修复）。
        #
        # 事故本体：本方法原先用代码常量整份重建文档，于是每一次真实写盘都会
        # 静默删掉 `amendments` 并把 schema_version 打回代码里的硬编码值。
        # 那 4 条 amendment 是 N=51 的全部论证链（探针误写剔除 / 种子 23->8 /
        # 8->37 / 37->51），由一次性迁移脚本写入、脚本跑完即删。也就是说：
        # **第一个真批次登记第一条试验时，账本的修订史会无声消失**，不报错、
        # 不告警，文件看起来完全正常。审计制品最坏的失效方式就是这种。
        #
        # 之所以此前从未暴露：`record()` 的幂等守卫在命中时于写盘之前 return，
        # 而真实账本里唯一那条记录一直命中。守卫一旦不命中（新试验、或 trial_id
        # 口径变更），这个缺陷立即生效。
        existing: dict[str, Any] = {}
        if self.path.exists():
            try:
                existing = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                # 读不回来就不要写：宁可拒绝登记，也不要用一份残缺文档覆盖
                # append-only 审计制品。
                raise TrialLedgerError(
                    f"refusing to overwrite unreadable ledger {self.path}: {exc}"
                ) from exc

        # 完整性闸（v2.28）：**写盘之前**用盘上的条目校验见证副本的前缀。
        # 顺序很重要——若先覆盖账本再校验，遇到分歧就会留下"账本已被改、见证却
        # 拒绝追加"的半成品状态，比一开始就拒绝更难收拾。
        # 分歧的含义是历史条目被编辑或删除（append-only 被破坏），此时拒绝登记：
        # 宁可这一次 look 记不上，也不要在一份已经不可信的审计制品上继续累加。
        prefix_status = check_witness_prefix(
            list(existing.get("entries") or []), load_witness(self.path)
        )
        if prefix_status["witness_status"] == "diverged":
            raise TrialLedgerError(
                f"refusing to record into a tampered ledger {self.path}: "
                f"{prefix_status['reason']}"
            )

        doc = {
            "kind": "v2_global_trial_ledger",
            # 迁移脚本可以抬高 schema_version，写盘**永不下调**（取 max）。
            "schema_version": max(
                LEDGER_SCHEMA_VERSION, int(existing.get("schema_version") or 0)
            ),
            "seed_history": {
                "prior_independent_looks": SEED_PRIOR_LOOKS,
                "v1_replay_explorations": SEED_V1_REPLAY_EXPLORATIONS,
                "v1_single_coin_families": SEED_V1_SINGLE_COIN_FAMILIES,
                "v1_crypto_harness_experiments": SEED_V1_CRYPTO_HARNESS_EXPERIMENTS,
                "x5_readonly_diagnostics_floor": SEED_X5_READONLY_DIAGNOSTICS,
                "note": (
                    "cross-asset rejected families are products of look_001~004 and "
                    "are NOT counted separately (v2.4 removed that double count; the "
                    "former '+16 families' figure had no auditable entity). v2.9 adds "
                    "the 29 v1 single-coin crypto families that DO have auditable "
                    "prereg+train_probe pairs under reports/experiments/ (23 swing-* "
                    "+ 6 ref6*); they produced performance estimates and set v2's "
                    "hunting-ground priorities, so the ledger's own counting rule "
                    "requires them. ref1_event_ml_veto is A-share and excluded "
                    "(cross-market pooling is still undecided, proposal §9.5 Q4). "
                    "v2.10 second sweep adds 6 crypto harness experiments "
                    "(exp_*.json with config.kind=crypto_strategy, each carrying "
                    "split_results performance metrics) and the rejection ledger's "
                    "own documented floor of 8 X5.2/X5.3a read-only 4h/1d "
                    "diagnostics (that ledger explicitly forbids dropping them from "
                    "the trial count). The true X5 combination count is "
                    "unreconstructable (temp scripts never committed) - a known "
                    "residual undercount, not to be guessed at."
                ),
            },
            "counting_rule": (
                "N = distinct specs entering the execution shell (v2.3). Counts "
                "toward seed: historical analyses on the same corpus that "
                "influenced candidate generation/screening AND produced a "
                "performance estimate; pure re-audits are not double-counted."
            ),
            "entries": self.entries,
        }

        # 保留制品里代码不产生的一切内容：`amendments` 是主角，但不写死它--
        # 将来任何迁移脚本加的新段落都不该被一次普通登记吞掉。
        for key, value in existing.items():
            if key not in doc:
                doc[key] = value
        # seed_history 的计数由代码常量做权威（它们喂 SEED_TRIAL_COUNT），
        # 但迁移脚本补的说明性字段（制品清单、口径注释）必须留住。
        old_seed = existing.get("seed_history")
        if isinstance(old_seed, dict):
            for key, value in old_seed.items():
                doc["seed_history"].setdefault(key, value)

        self.path.write_text(
            json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        # 封链：把新条目追加进 append-only 见证副本。这样"改历史条目"在下一次
        # 登记时就会被 fail-closed 抓到，而不是永远静默。
        append_witness(self.path, self.entries)
        return trial_id
