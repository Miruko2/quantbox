"""v2 验证通道 v1 CLI：账本状态 / 窗口长度 / 名单冻结 / 窗口判决 / 全流程校准。

- `status`、`horizon`：只读。
- `calibrate`：合成市场上的全流程空白对照（零 N）；`effective-n`：有效试验数披露（零 N）。
- `looks`：look log 汇总（真实语料上的每一次历史回测，只记身份不记收益）与当前 n_screened。
- `freeze`：不带 `--confirm` 只打印将要冻结的名单与各自窗口（零写入）；带 `--confirm`
  才写验证账本。窗口从冻结后的第一个 00:00 UTC 开始，任意 365 天最多冻结 4 份名单，
  冻结后不可撤回。
- `run`：不带 `--confirm` 只做 preflight（不读窗口绩效、零写入）；带 `--confirm` 才开窗，
  每个候选只有这一次，开窗后的任何失败也记账。

不下单、不访问账户、不碰全局试验账本；协议见
`quantbox/research/protocols/validation_channel_v1.json`。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer

v2_validation_app = typer.Typer(
    help="v2 验证通道 v1：账本状态、窗口长度、名单冻结、窗口判决（每候选只读一次）",
    no_args_is_help=True,
)


def _emit(doc: object) -> None:
    sys.stdout.write(json.dumps(doc, ensure_ascii=False, indent=2, default=str) + "\n")


def _fail(message: str, code: int = 2) -> None:
    print(message, file=sys.stderr)
    raise typer.Exit(code=code)


def _load(path: Path, what: str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _fail(f"{what} 读不出来: {exc}")
        raise AssertionError("unreachable") from exc


@v2_validation_app.command("status")
def status_cmd(
    ledger: Optional[Path] = typer.Option(None, "--ledger", help="验证账本（默认 reports/v2_validation_ledger.json）"),
    anchor: Optional[Path] = typer.Option(None, "--anchor", help="锚文件（默认仓库根 V2_VALIDATION_ANCHOR.json）"),
) -> None:
    """哈希链 + 锚 + 每个候选的状态与最早开窗时间（只读）。退出码 0=链与锚一致。"""
    from quantbox.research.v2_validation_channel import ValidationChannelError, validation_status

    try:
        report = validation_status(ledger, anchor_path=anchor)
    except ValidationChannelError as exc:
        _fail(f"验证账本校验失败: {exc}")
    _emit(report)
    if not report["passed"]:
        raise typer.Exit(code=2)


@v2_validation_app.command("horizon")
def horizon_cmd(
    sr: float = typer.Option(..., "--sr", help="发现期逐事件 SR（净保证金收益）"),
    events_per_day: float = typer.Option(..., "--events-per-day", help="发现期每天事件数"),
    discovery_events: int = typer.Option(..., "--discovery-events", min=2, help="发现期事件数（SR 的样本量）"),
    screened: int = typer.Option(1, "--screened", min=1, help="通道期内已评估的发现期候选数（含本候选）"),
    n: int = typer.Option(1, "--n", help="名单大小（1..3）"),
) -> None:
    """按冻结的窗口规则算需要多少天未读数据（零 N，只算术）。"""
    from quantbox.research.v2_validation_channel import ValidationChannelError, validation_horizon

    try:
        out = validation_horizon(
            n_shortlist=n, discovery_per_event_sr=sr, events_per_day=events_per_day,
            discovery_events=discovery_events, n_screened=screened,
        )
    except ValidationChannelError as exc:
        _fail(str(exc))
    _emit(out)


@v2_validation_app.command("freeze")
def freeze_cmd(
    shortlist_id: str = typer.Argument(..., help="名单 id（小写 slug）"),
    candidate: list[str] = typer.Option(
        ..., "--candidate", help="spec.json=audit.json（发现期规格与其层②审计），可重复，最多 3 个",
    ),
    ledger: Optional[Path] = typer.Option(None, "--ledger"),
    anchor: Optional[Path] = typer.Option(None, "--anchor"),
    confirm: bool = typer.Option(False, "--confirm", help="真的冻结（不可撤回，占用一个窗口起点和一年 4 份名单的额度）"),
) -> None:
    """冻结一份验证名单：窗口从冻结后的第一个 00:00 UTC 开始。不带 --confirm 只打印计划。"""
    from datetime import datetime, timedelta, timezone

    from quantbox.research.v2_validation_channel import (
        ValidationChannelError,
        ValidationLedger,
        freeze_budget,
        shortlist_candidate_from_discovery,
        validation_horizon,
        window_start_for_freeze,
        write_validation_anchor,
    )

    candidates = []
    try:
        for item in candidate:
            spec_path, sep, audit_path = item.partition("=")
            if not sep:
                _fail(f"--candidate 需要 spec.json=audit.json，收到 {item!r}")
            candidates.append(shortlist_candidate_from_discovery(
                _load(Path(spec_path), "spec"), _load(Path(audit_path), "discovery audit"),
            ))
        if not confirm:
            now = datetime.now(timezone.utc)
            start = window_start_for_freeze(now)
            planned = []
            for c in candidates:
                horizon = validation_horizon(
                    n_shortlist=len(candidates),
                    discovery_per_event_sr=c["discovery_per_event_sr"],
                    events_per_day=c["events_per_day"],
                    discovery_events=c["discovery_events"],
                    n_screened=c["n_screened"],
                )
                planned.append({
                    **c,
                    "horizon": horizon,
                    "window_end_if_frozen_now": (
                        (start + timedelta(days=horizon["horizon_days"])).isoformat()
                        if horizon["feasible"] else None
                    ),
                })
            _emit({
                "dry_run": True,
                "shortlist_id": shortlist_id,
                "window_start_if_frozen_now": start.isoformat(),
                "freeze_budget": freeze_budget(ValidationLedger.load(ledger).shortlists(), at=now),
                "candidates": planned,
                "note": (
                    "nothing written; add --confirm to freeze (irreversible: the window starts "
                    "at the next 00:00 UTC and uses one of the 4 shortlists allowed per 365 days)"
                ),
            })
            return
        vledger = ValidationLedger.load(ledger)
        entry = vledger.freeze_shortlist(shortlist_id=shortlist_id, candidates=candidates)
        write_validation_anchor(vledger, anchor_path=anchor)
    except ValidationChannelError as exc:
        _fail(f"拒绝冻结: {exc}")
    _emit(entry)


@v2_validation_app.command("calibrate")
def calibrate_cmd(
    scenario: str = typer.Option("null", "--scenario", help="null（无 edge）/ planted（持续 edge）/ decaying（只在沙盒里有）"),
    edge: float = typer.Option(0.0, "--edge", help="植入的反转幅度（标的口径，按 spike 平均）；null 必须为 0"),
    worlds: int = typer.Option(20, "--worlds", min=1, help="合成世界数"),
    candidates: int = typer.Option(8, "--candidates", min=1, help="每个世界搜索的候选数（参数网格变体）"),
    discovery: str = typer.Option("full", "--discovery", help="full=真层②套件；backtest=只算发现期 SR（只出压力段）"),
    workers: int = typer.Option(1, "--workers", min=1, help="并行进程数"),
    seed0: int = typer.Option(20260928, "--seed0", help="首个世界的种子"),
    write: bool = typer.Option(False, "--write", help="把完整制品写到 reports/v2_pipeline_calibration/"),
) -> None:
    """全流程空白对照（零 N，只用合成数据）：噪声会不会被验证通过，真 edge 能不能被确认。"""
    from quantbox.research.pipeline_calibration import (
        CalibrationError,
        RunConfig,
        run_calibration,
        write_calibration,
    )

    try:
        run = RunConfig(scenario=scenario, edge=edge, n_candidates=candidates, discovery=discovery)
        doc = run_calibration(run, worlds=worlds, seed0=seed0, workers=workers, progress=True)
    except CalibrationError as exc:
        _fail(f"校准无法执行: {exc}")
    path = str(write_calibration(doc)) if write else None
    _emit({"artifact": path, "config": doc["config"], "summary": doc["summary"]})


@v2_validation_app.command("effective-n")
def effective_n_cmd(
    write: bool = typer.Option(False, "--write", help="把制品写到 reports/v2_effective_trials/"),
) -> None:
    """全局账本的有效试验数：按持仓相关性聚类（只读信号输入，不读收益，零 N，只披露）。"""
    from datetime import datetime, timezone

    from quantbox.paths import REPORTS_DIR
    from quantbox.research.effective_trials import ledger_effective_trials

    doc = ledger_effective_trials()
    path = None
    if write:
        out = REPORTS_DIR / "v2_effective_trials"
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = out / f"effective_trials_{stamp}.json"
        target.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        path = str(target)
    _emit({"artifact": path, **{k: v for k, v in doc.items() if k != "entries"}})


@v2_validation_app.command("looks")
def looks_cmd(
    log: Optional[Path] = typer.Option(None, "--log", help="look log（默认 reports/v2_look_log.jsonl）"),
) -> None:
    """look log 汇总：真实语料上的每一次历史回测（只读，不含任何收益）+ 通道期筛选数。退出码 0=链完整。"""
    from quantbox.research.v2_look_log import LookLogError, summarize_looks
    from quantbox.research.v2_trial_ledger import GlobalTrialLedger
    from quantbox.research.v2_validation_channel import ValidationChannelError, channel_era_screened

    try:
        report = summarize_looks(log)
        screened = channel_era_screened(GlobalTrialLedger.load(), look_log_path=log)
    except (LookLogError, ValidationChannelError) as exc:
        _fail(f"look log 校验失败: {exc}")
    _emit({**report, "n_screened_now": screened})


@v2_validation_app.command("run")
def run_cmd(
    shortlist_id: str = typer.Argument(..., help="已冻结的名单 id"),
    trial_id: str = typer.Argument(..., help="名单内候选的 trial_id"),
    spec: Path = typer.Option(..., "--spec", help="冻结时的规格 JSON"),
    audit: Path = typer.Option(..., "--audit", help="冻结时的层②审计 JSON"),
    ledger: Optional[Path] = typer.Option(None, "--ledger"),
    anchor: Optional[Path] = typer.Option(None, "--anchor"),
    confirm: bool = typer.Option(False, "--confirm", help="真的开窗判决（每候选一次，不可重来）"),
) -> None:
    """窗口判决。不带 --confirm 只做 preflight：退出码 0=就绪，2=未就绪（均零写入）。"""
    from quantbox.core.provenance import resolve_code_commit_str
    from quantbox.research.v2_validation_channel import ValidationChannelError
    from quantbox.research.v2_validation_runner import (
        ValidationReadFailed,
        ValidationRunnerError,
        preflight_validation_window,
        run_validation_window,
    )

    kwargs = {
        "shortlist_id": shortlist_id,
        "trial_id": trial_id,
        "spec_path": spec,
        "discovery_audit_path": audit,
        "ledger_path": ledger,
    }
    if not confirm:
        try:
            report = preflight_validation_window(**kwargs)
        except (ValidationRunnerError, ValidationChannelError) as exc:
            _fail(f"preflight 无法执行: {exc}")
        _emit(report)
        if not report["ready"]:
            raise typer.Exit(code=2)
        return
    commit = resolve_code_commit_str()
    if commit == "unknown":
        _fail("解析不出代码 commit；判决必须绑定已提交的代码")
    try:
        out = run_validation_window(**kwargs, anchor_path=anchor, code_commit=commit)
    except ValidationReadFailed as exc:
        _fail(f"开窗后失败（已记账，需用户裁定）: {exc}", code=3)
    except (ValidationRunnerError, ValidationChannelError) as exc:
        _fail(f"未开窗，拒绝执行: {exc}")
    _emit(out)
