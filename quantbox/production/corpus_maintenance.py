"""A 股语料的每日维护链（单进程、顺序执行）。

为什么这一层在 Python 而不在 shell 包装脚本里：正式起点门（2026-08-01 之前绝不调用
reconcile）是一条**语义**约束，它依赖 `corpus_gap_monitor.FORMAL_MONITOR_START`。
如果门写在 shell 里、而 Python 侧另有一套空窗口判断，就有两份实现会漂移；更要紧的是
shell 里的那份没法被 pytest 真正执行（脚本必须硬编码 /opt/quantbox 的绝对路径，本机
跑不了），于是"8 月前 ledger 一个字节都不动"只能靠读代码相信，而不是被验证。

放在这里之后：
  * 只有一份门；
  * `systemd` 的 ExecStart 直接是项目 venv 的 python，不再需要包装脚本；
  * "模拟 2026-07-31 跑整条链，ledger 不创建、不改变、exit 0" 是一条真实可执行的测试。

顺序与容错（与 shell 版本相同的硬约束）：
  * 先 reconcile 再 gap-check——reconcile 写 append-only ledger，gap-check 读它并判断
    冻结月份分母是否偏离；两者并发会让 gap report 封存"对账进行到一半"的中间状态。
  * **无论 reconcile 是否报业务 blocker（甚至抛 fail-closed 异常），都继续生成 gap
    report**：真正出问题的那一天恰好没有监控制品，事后无从追溯。
  * 退出码取各步最坏者。不掩盖 2——8 月起 exit 2 表示真实逾期缺口/日历冲突/权威台账
    不可用，那正是这条链存在的理由。
  * 绝不执行 init / freeze-month / amend-month（治理动作，必须人工）。
  * 绝不放宽权威校验（不传 allow_replay_ledger）。

联网口径（诚实说明）：权威日历与 ledger 的判定全部读本地不可变快照，不依赖联网；
`gap-check` 默认的指数交叉校验**可能**联网，上游不可用时只记 ``cross_check_unavailable``
（degraded），绝不冒充日历冲突、也不影响退出码。因此这条链是"离线判定 + 可选联网旁证"，
不是完全离线。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from quantbox.paths import DATA_DIR

__all__ = [
    "LEDGER_START",
    "run_maintenance",
]

# 台账补登起点：7 月既有语料也要入账（informational 月份不影响正式门）。
LEDGER_START = "2026-07-01"


def run_maintenance(
    *,
    now: datetime | None = None,
    data_root: Path | str = DATA_DIR,
    ledger_path: Path | str | None = None,
    calendar_dir: Path | str | None = None,
    report_dir: Path | str | None = None,
    index_days_provider=None,
) -> dict:
    """跑一遍维护链，返回 ``{"steps", "exit_code", "today", ...}``。"""
    from quantbox.production.corpus_gap_monitor import (
        FORMAL_MONITOR_START,
        CorpusGapMonitorError,
        _as_shanghai,
        check_corpus_gaps,
        write_gap_report,
    )
    from quantbox.production.corpus_ledger import CorpusLedgerError, reconcile

    now_sh = _as_shanghai(now)
    today = now_sh.date().isoformat()
    steps: list[dict] = []
    worst = 0

    # ---- 正式起点门 ----------------------------------------------------------
    # 2026-08-01 之前**完全不调用 reconcile**。它不是空窗口（LEDGER_START 是 7 月），
    # 所以不会自己变成 no-op；而 timer 随部署即 enable，可能先于人工
    # `corpus-ledger init` 触发。那时跑 reconcile 会去创建/写入一份还没有 authority
    # contract 的 ledger（身份未定），或者因为服务器还没有日历快照而直接失败——
    # 两种都不该由一个自动 timer 造成。
    before_formal_start = today < FORMAL_MONITOR_START
    if before_formal_start:
        steps.append({
            "step": "reconcile",
            "status": "skipped",
            "reason": "before_formal_monitor_start",
            "detail": (
                f"today={today} < {FORMAL_MONITOR_START}; the ledger must stay "
                "byte-identical until it has been initialised manually with an "
                "explicit authority role"
            ),
            "exit_code": 0,
        })
    else:
        try:
            out = reconcile(
                start=LEDGER_START, end=today,
                data_root=data_root, ledger_path=ledger_path,
                calendar_dir=calendar_dir, now=now_sh,
            )
            steps.append({
                "step": "reconcile",
                "status": "ok" if not out["exit_code"] else "blocked",
                "exit_code": out["exit_code"],
                "window": out["window"],
                "appended": out["appended"],
                "skipped_idempotent": out["skipped_idempotent"],
                "blockers": out["blockers"],
            })
            worst = max(worst, int(out["exit_code"]))
        except CorpusLedgerError as exc:
            # 不 re-raise：第 2 步必须照跑，否则出问题的那天没有监控制品。
            steps.append({
                "step": "reconcile",
                "status": "failed",
                "exit_code": 2,
                "error": str(exc),
            })
            worst = max(worst, 2)

    # ---- gap-check：无条件执行 ----------------------------------------------
    try:
        report = check_corpus_gaps(
            start=FORMAL_MONITOR_START, end=today,
            data_root=data_root, calendar_dir=calendar_dir,
            now=now_sh, index_days_provider=index_days_provider,
            # 绝不放宽：本机 replay 台账不得冒充权威轨。
            allow_replay_ledger=False,
        )
        path = write_gap_report(report, report_dir=report_dir)
        steps.append({
            "step": "gap_check",
            "status": "ok" if not report["exit_code"] else "blocked",
            "exit_code": report["exit_code"],
            "verdict": report["verdict"],
            "blockers": report["blockers"],
            "report_path": Path(path).as_posix(),
            "report_sha256": report["report_sha256"],
        })
        worst = max(worst, int(report["exit_code"]))
    except CorpusGapMonitorError as exc:
        steps.append({
            "step": "gap_check",
            "status": "failed",
            "exit_code": 2,
            "error": str(exc),
        })
        worst = max(worst, 2)

    return {
        "kind": "ashare_corpus_maintenance_run",
        "today": today,
        "generated_at": now_sh.isoformat(),
        "formal_monitor_start": FORMAL_MONITOR_START,
        "ledger_start": LEDGER_START,
        "before_formal_start": before_formal_start,
        "steps": steps,
        "exit_code": worst,
    }
