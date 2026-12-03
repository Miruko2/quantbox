"""A 股严格语料的交易日缺口监控（只读，落不可变报告）。

为什么需要它：`ashare_strict_pit_decision_v1.formal_gate_two_complete_months` 的
完整月定义是"该月**所有交易日**均有 accepted PIT/events"，而
`strict_adjudicator.complete_months()` 是**全有全无**的——8 月任何一个交易日最终
没能 accepted，8 月就不是完整月，最早的合格月对从 8+9 变成 9+10，正式裁决从 10 月初
滑到 11 月初。没有部分 credit。

所以这个监控不是运维卫生，是进度关键路径上唯一的保险。它要监控的**不是"文件存在"**，
而是"能否被 `ScreenBacktest._verify_replay_sidecar` 接受"：dataset 正确、文件名日期
与 sidecar ``date`` 一致、``closed is True``、``audit_passed is True``，四条全过才算
一天。判据直接复用那个函数本体（不是复制一份），否则监控和判定器会在不同的口径上
各自"通过"。

三个刻意的边界：

  * **分母来自被钉住的日历快照**（`quantbox.data.trading_calendar`），不是
    ``idx_close.index``。理由见该模块 docstring：指数日线少一天会让不完整月被判为
    完整（假通过）。
  * **只检查已经到期的交易日**。当天尚未收盘、以及仍在次日 06:10（Asia/Shanghai）
    恢复宽限期内的日期，分别报 ``future`` / ``pending_recovery``，不提前算缺口。
    服务器的 preopen_recovery 路径实测可用（0722/0724/0727 四项校验全过），把宽限期
    内的空缺报成缺口只会制造每天都响的假警报。
  * **A3 正式监控从 2026-08-01 开始**。7 月只从 13 日才有语料，它的历史不完整是
    既有事实，只作 ``informational``，不得让监控永久 exit 2。

只读契约：不补文件、不改 sidecar、不追加 ledger（ledger 是下一项工程）。
"""

from __future__ import annotations

import json
import os
from datetime import datetime, time as _clock_time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from quantbox.core.hashing import canonical_json, sha256_bytes
from quantbox.data.trading_calendar import (
    TradingCalendarError,
    cross_check_index_calendar,
    load_trading_days,
)
from quantbox.paths import DATA_DIR, REPORTS_DIR

__all__ = [
    "DUE_AT_POLICY",
    "FORMAL_MONITOR_START",
    "GAP_REPORT_DIR",
    "RECOVERY_DEADLINE",
    "MONITOR_KIND",
    "MONITOR_SCHEMA_VERSION",
    "CorpusGapMonitorError",
    "check_corpus_gaps",
    "write_gap_report",
]

SHANGHAI = ZoneInfo("Asia/Shanghai")
GAP_REPORT_DIR = REPORTS_DIR / "automation" / "ashare_corpus_gap"
MONITOR_KIND = "ashare_corpus_gap_report"
MONITOR_SCHEMA_VERSION = 1

# A3 正式完整月监控起点。7 月语料从 13 日才开始，不构成完整月（协议
# first_eligible_month_pair = 2026-08 + 2026-09），因此更早的日期只作 informational。
FORMAL_MONITOR_START = "2026-08-01"

# 收盘时刻：早于此不认为该交易日的语料"应当已存在"。
MARKET_CLOSE = _clock_time(15, 0)

# 恢复完成的宽限截止时刻（**下一个自然日**，不是下一个交易日）。
#
# 两个都踩过的坑：
#   * 06:10 是服务器 preopen_recovery 的**启动**时刻，不是完成时刻。以它为截止点会在
#     任务执行途中误报——实测 2026-07-24（周五）那份快照是在周六 06:13 才恢复完成的。
#   * 用"下一个**交易日** 06:xx"会把周五的缺口拖到周一才暴露，白丢两天反应时间；
#     而恢复任务本身是按自然日跑的（周六照跑，上面那次就是证据）。
#
# **2026-08-22 改为 08:40（原 06:30）**：`quantbox-ashare-trigger.timer` 的早间恢复
# 从 1 次（06:10）加到 3 次（06:10 / 07:10 / 08:10），因为 2026-08-13 的 PIT 就是死在
# "合法窗口九小时、却只安排一次尝试"上（当日四次收盘尝试全被数据源拦截，次日 06:10
# 又没触发，Persistent 补跑落在 09:13、距 09:15 截止只剩两分钟）。截止时刻必须晚于
# **最后一次**早间尝试，否则监控会把一个仍然可以合法补上的日子判成 overdue。
# 08:40 = 08:10 + 30 分钟完成余量（原来是 06:10 + 20 分钟；余量随尝试次数一起放宽，
# 因为最后一次尝试要与前两次争同一个数据源）。
#
# 代价说清：缺口从"次日 06:35 被判"变成"次日 08:45 被判"，**晚 2 小时**。换来的是
# 判定不再与恢复机制自相矛盾——在 06:35 就宣布 overdue 而 07:10/08:10 还会去补，
# 那种红是假红，只会训练人忽略它。
#
# 改这个常量会改变历史报告的可比性，所以每份报告都记 ``due_at_policy``，让"当时按
# 哪条规则判的"留在制品里；策略串同时改版本，旧报告因此仍可辨识。
RECOVERY_DEADLINE = _clock_time(8, 40)
DUE_AT_POLICY = "next_calendar_day_08:40_Asia/Shanghai_recovery_completion_grace_v2"

STATUS_ACCEPTED = "accepted"
STATUS_FUTURE = "future"
STATUS_PENDING = "pending_recovery"
STATUS_OVERDUE = "overdue_gap"
STATUS_REJECTED = "rejected"

CROSS_CHECK_UNAVAILABLE = "cross_check_unavailable"


class CorpusGapMonitorError(RuntimeError):
    """监控必要输入不可用（fail-closed；不猜、不补）。"""


def _as_shanghai(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(SHANGHAI)
    if now.tzinfo is None:
        return now.replace(tzinfo=SHANGHAI)
    return now.astimezone(SHANGHAI)


def _due_at(day: str) -> str:
    """该交易日语料的到期时刻：**下一个自然日** 06:30（Asia/Shanghai）。

    刻意不看交易日历：恢复任务按自然日运行，周五的语料在周六早晨就该齐了。
    """
    following = (datetime.fromisoformat(day) + timedelta(days=1)).date()
    return datetime.combine(following, RECOVERY_DEADLINE, SHANGHAI).isoformat()


def _classify_timing(day: str, now: datetime) -> str:
    """未 accepted 的日期按时点归类：future / pending_recovery / overdue_gap。"""
    close_at = datetime.combine(
        datetime.fromisoformat(day).date(), MARKET_CLOSE, SHANGHAI,
    )
    if now < close_at:
        return STATUS_FUTURE
    if now < datetime.fromisoformat(_due_at(day)):
        return STATUS_PENDING
    return STATUS_OVERDUE


def _verify_day(data_root: Path, day: str) -> tuple[bool, list[str]]:
    """复用严格回放自己的接受判据；返回 ``(accepted, reasons)``。"""
    # 局部 import：monitor 只在被调用时才需要回放模块（它拉 pandas 与打分链路）。
    from quantbox.research.screen_backtest import ScreenBacktest

    compact = day.replace("-", "")
    reasons: list[str] = []
    pit_meta, pit_error = ScreenBacktest._verify_replay_sidecar(
        data_root / "pit" / f"spot_{compact}.parquet",
        dataset="ashare_pit", date_compact=compact,
    )
    if pit_error:
        reasons.append(f"pit:{pit_error}")
    event_meta, event_error = ScreenBacktest._verify_replay_sidecar(
        data_root / "events" / "daily" / f"{compact}.parquet",
        dataset="ashare_events", date_compact=compact,
    )
    if event_error:
        reasons.append(f"events:{event_error}")
    accepted = not reasons and pit_meta is not None and event_meta is not None
    return accepted, reasons


def _default_index_days(start: str, end: str) -> dict:
    """从 ``fetch_index_daily`` 派生已收盘交易日；不可用时诚实报 unavailable。

    刻意**不**把"取不到指数"伪装成日历冲突：那会让一次网络抖动看起来像日历出错。
    """
    try:
        from quantbox.data.ashare import fetch_index_daily
    except Exception as exc:  # noqa: BLE001 - 只记录类型
        return {"status": CROSS_CHECK_UNAVAILABLE, "reason": f"import_failed:{type(exc).__name__}"}
    try:
        frame = fetch_index_daily(bars=5000)
    except Exception as exc:  # noqa: BLE001
        return {"status": CROSS_CHECK_UNAVAILABLE, "reason": f"fetch_failed:{type(exc).__name__}"}
    if frame is None or getattr(frame, "empty", True):
        # fetch_index_daily 自己在失败时返回空表而不抛，所以空表就是"源不可用"。
        return {"status": CROSS_CHECK_UNAVAILABLE, "reason": "index_source_returned_empty"}
    days = sorted({str(d.date()) for d in frame.index})
    return {"status": "ok", "days": [d for d in days if start <= d <= end]}


def _not_started_report(start: str, end: str, now_sh: datetime) -> dict:
    """正式监控起点之前的空报告：明确 verdict，不假装检查过，也不报故障。"""
    report = {
        "schema_version": MONITOR_SCHEMA_VERSION,
        "kind": MONITOR_KIND,
        "generated_at": now_sh.isoformat(),
        "generated_at_utc": now_sh.astimezone(timezone.utc).isoformat(),
        "cutoff_shanghai": now_sh.isoformat(),
        "window": {"start": start, "end": end},
        "formal_monitor_start": FORMAL_MONITOR_START,
        "due_at_policy": DUE_AT_POLICY,
        "calendar": {},
        "expected_trading_days": [],
        "expected_count": 0,
        "due_count": 0,
        "accepted_dates": [],
        "future_dates": [],
        "pending_recovery_dates": [],
        "overdue_gap_dates": [],
        "rejected_dates": [],
        "informational_dates": [],
        "per_date": [],
        "cross_check": {
            "status": CROSS_CHECK_UNAVAILABLE,
            "reason": "formal_monitoring_has_not_started",
            "agree": None, "conflicts": [], "blocked_dates": [],
        },
        "corpus_ledger": "not_checked",
        "corpus_authority": {"checked": False},
        "frozen_month_divergence": [],
        "months_invalidated_for_formal_gate": [],
        "blockers": [],
        "verdict": "formal_monitoring_not_started",
        "exit_code": 0,
        "read_only": True,
        "appends_ledger": False,
    }
    report["report_sha256"] = sha256_bytes(canonical_json(report))
    return report


def check_corpus_gaps(
    *,
    start: str | None = None,
    end: str | None = None,
    data_root: Path | str = DATA_DIR,
    calendar_dir: Path | str | None = None,
    now: datetime | None = None,
    index_days_provider=None,
    allow_replay_ledger: bool = False,
) -> dict:
    """只读检查 ``[start, end]`` 内每个交易日的 accepted 状态。

    ``allow_replay_ledger``：正式月份默认要求 role=authoritative 且契约有效的 ledger，
    缺失即 exit 2。本机只是想看看语料现状时可以显式放行——刻意做成显式参数而不是默认
    宽松，否则「本机看着正常」会再一次冒充「权威轨正常」。

    ``start`` 默认 `FORMAL_MONITOR_START`，``end`` 默认日历覆盖的当年末尾与
    检查时点较早者所在月末——调用方通常显式传 A3 的两个月。
    """
    data_root = Path(data_root)
    now_sh = _as_shanghai(now)
    start = start or FORMAL_MONITOR_START
    end = end or now_sh.date().isoformat()

    if start > end:
        # 8 月开始之前（start=2026-08-01 > end=今天）必须是安全的 no-op：
        # 让每日 maintenance unit 在正式监控起点之前报假故障，等于上线第一天就把
        # 告警训练成噪音。
        return _not_started_report(start, end, now_sh)

    try:
        calendar = load_trading_days(start, end, calendar_dir=calendar_dir)
    except TradingCalendarError as exc:
        # 必要输入不可用：不推算、不降级。
        raise CorpusGapMonitorError(str(exc)) from exc

    trade_dates: list[str] = list(calendar["trade_dates"])
    rows: list[dict] = []
    for day in trade_dates:
        accepted, reasons = _verify_day(data_root, day)
        if accepted:
            status = STATUS_ACCEPTED
        else:
            timing = _classify_timing(day, now_sh)
            if timing == STATUS_OVERDUE and reasons and not all(
                r.endswith("data_file_missing_or_symlink") for r in reasons
            ):
                # 文件在但过不了四条校验：这是"拒绝"，不是"没采到"，排查方向不同。
                status = STATUS_REJECTED
            else:
                status = timing
        rows.append({
            "date": day,
            "status": status,
            "reasons": reasons,
            "due_at": _due_at(day),
            "informational_only": day < FORMAL_MONITOR_START,
        })

    def _dates(status: str, *, formal_only: bool = False) -> list[str]:
        return [
            r["date"] for r in rows
            if r["status"] == status and (not formal_only or not r["informational_only"])
        ]

    # 交叉校验：只比双方共同且**已经到期**的区间。
    due_dates = [
        r["date"] for r in rows if r["status"] not in (STATUS_FUTURE, STATUS_PENDING)
    ]
    provider = index_days_provider or _default_index_days
    index_result = provider(start, end) if due_dates else {
        "status": CROSS_CHECK_UNAVAILABLE, "reason": "no_due_trading_day_yet",
    }
    if index_result.get("status") == "ok":
        cross = cross_check_index_calendar(
            due_dates, index_result.get("days") or [],
            start=due_dates[0], end=due_dates[-1],
        )
        cross["status"] = "ok"
    else:
        cross = {
            "status": CROSS_CHECK_UNAVAILABLE,
            "reason": index_result.get("reason"),
            "agree": None,
            "conflicts": [],
            "blocked_dates": [],
            "note": (
                "index source unavailable; this is NOT a calendar conflict and no "
                "side is auto-selected"
            ),
        }

    # 冻结月份分母是否已与当前权威日历偏离。reconcile 遇到偏离会停止入账，如果每日
    # 监控仍显示正常，问题会被延迟很久才暴露，所以这里必须同样 exit 2。
    # 只读 ledger，不写。
    formal_months = sorted({
        d[:7] for d in trade_dates if d >= FORMAL_MONITOR_START
    })
    divergence: list[dict] = []
    invalidated: list[str] = []
    ledger_state = "absent"
    authority_state: dict = {"checked": False}
    if formal_months:
        from quantbox.production.corpus_ledger import (
            ENTRY_MONTH_AMENDMENT,
            ROLE_AUTHORITATIVE,
            CorpusLedgerError,
            default_ledger_path,
            frozen_month_divergence,
            read_ledger,
            verify_authority,
        )
        ledger_file = default_ledger_path(data_root)
        try:
            entries = read_ledger(ledger_file)
        except CorpusLedgerError as exc:
            raise CorpusGapMonitorError(f"corpus ledger unreadable: {exc}") from exc
        # 正式月份必须由 role=authoritative 且契约有效的 ledger 承载。本机 replay
        # 台账即使文件完整也不算，除非调用方显式 allow_replay_ledger。
        try:
            authority_state = verify_authority(
                ledger_file, require_role=ROLE_AUTHORITATIVE,
            )
        except CorpusLedgerError as exc:
            authority_state = {"valid": False, "errors": [str(exc)], "role": None}
        authority_state["checked"] = True
        if entries:
            ledger_state = "present"
            divergence = frozen_month_divergence(
                formal_months, entries, calendar_dir=calendar_dir,
            )
            invalidated = sorted({
                e["month"] for e in entries
                if e.get("kind") == ENTRY_MONTH_AMENDMENT
                and e.get("month") in formal_months
                and e.get("invalidated_for_formal_gate") is True
            })

    overdue = _dates(STATUS_OVERDUE, formal_only=True)
    rejected = _dates(STATUS_REJECTED, formal_only=True)
    blockers: list[str] = []
    if overdue:
        blockers.append("overdue_accepted_day_gap")
    if rejected:
        blockers.append("sidecar_verification_failed")
    if cross.get("conflicts"):
        blockers.append("trading_calendar_conflict_with_index")
    if divergence:
        blockers.append("frozen_month_calendar_diverged")
    if invalidated:
        blockers.append("month_invalidated_for_formal_gate")
    if (
        authority_state.get("checked")
        and not authority_state.get("valid")
        and not allow_replay_ledger
    ):
        blockers.append("no_authoritative_corpus_ledger")

    side = calendar["sidecar"]
    report = {
        "schema_version": MONITOR_SCHEMA_VERSION,
        "kind": MONITOR_KIND,
        "generated_at": now_sh.isoformat(),
        "generated_at_utc": now_sh.astimezone(timezone.utc).isoformat(),
        "cutoff_shanghai": now_sh.isoformat(),
        "window": {"start": start, "end": end},
        "formal_monitor_start": FORMAL_MONITOR_START,
        # 到期规则留痕：改常量会改变历史报告的可比性，规则本身必须写在制品里。
        "due_at_policy": DUE_AT_POLICY,
        "calendar": {
            "snapshot": calendar["snapshot_name"],
            "path": Path(calendar["snapshot"]).as_posix(),
            "data_sha256": side.get("data_sha256"),
            "content_sha256": side.get("content_sha256"),
            "coverage_start": side.get("coverage_start"),
            "coverage_end": side.get("coverage_end"),
            "source": side.get("source"),
            "queried_at": side.get("queried_at"),
            "rejected_snapshots": calendar.get("rejected_snapshots") or [],
        },
        "expected_trading_days": trade_dates,
        "expected_count": len(trade_dates),
        "due_count": len(due_dates),
        "accepted_dates": _dates(STATUS_ACCEPTED),
        "future_dates": _dates(STATUS_FUTURE),
        "pending_recovery_dates": _dates(STATUS_PENDING),
        "overdue_gap_dates": overdue,
        "rejected_dates": rejected,
        "informational_dates": [
            r["date"] for r in rows
            if r["informational_only"] and r["status"] != STATUS_ACCEPTED
        ],
        "per_date": rows,
        "cross_check": cross,
        "corpus_ledger": ledger_state,
        "corpus_authority": {
            "checked": bool(authority_state.get("checked")),
            "valid": authority_state.get("valid"),
            "role": authority_state.get("role"),
            "errors": list(authority_state.get("errors") or []),
            "contract_sha256": authority_state.get("contract_sha256"),
            "allow_replay_ledger": allow_replay_ledger,
        },
        "frozen_month_divergence": divergence,
        "months_invalidated_for_formal_gate": invalidated,
        "blockers": blockers,
        "verdict": "clean" if not blockers else "blocked",
        "exit_code": 0 if not blockers else 2,
        # 只读契约：本报告不改任何输入，也不追加 ledger。
        "read_only": True,
        "appends_ledger": False,
    }
    report["report_sha256"] = sha256_bytes(canonical_json(report))
    return report


def write_gap_report(
    report: dict,
    *,
    report_dir: Path | str | None = None,
) -> Path:
    """原子写入不可变报告；同名文件一律拒绝覆盖。"""
    directory = Path(report_dir) if report_dir is not None else GAP_REPORT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromisoformat(report["generated_at"]).astimezone(
        timezone.utc,
    ).strftime("%Y%m%dT%H%M%SZ")
    target = directory / f"gap_{stamp}.json"
    if target.exists():
        raise CorpusGapMonitorError(
            f"refusing to overwrite an existing gap report: {target.name}"
        )
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, target)
    return target
