# -*- coding: utf-8 -*-
"""v2 批次编排器（⑤）CLI：月度批次注册 / 状态 / 对账。

全部只读或 append-only 写制品；不下单、不访问账户、不改冻结协议。
注册命令会 fail-closed 拒绝：非每月 1 日、补注册、账本对不上、
成员带层② blocker、同批重复注册。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from quantbox.paths import ROOT

v2_batch_app = typer.Typer(
    help="v2 批次编排器（⑤）：层③批次注册、总止损状态、矿机日志↔账本对账"
)

_err = lambda msg: print(msg, file=sys.stderr)  # noqa: E731


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@v2_batch_app.command("reconcile")
def reconcile_cmd(
    batch_dir: Path = typer.Argument(
        ..., help="矿机批次目录（含 generations.jsonl）"
    ),
    ledger: Path = typer.Option(
        ROOT / "reports" / "v2_global_trial_ledger.json", "--ledger",
        help="全局试验账本路径",
    ),
) -> None:
    """矿机日志 ↔ 全局账本对账（只读）。退出码 0=对上，2=对不上。"""
    from quantbox.research.v2_batch_orchestrator import (
        OrchestratorError,
        reconcile_miner_log,
    )
    from quantbox.research.v2_trial_ledger import GlobalTrialLedger

    try:
        out = reconcile_miner_log(
            Path(batch_dir) / "generations.jsonl", GlobalTrialLedger.load(ledger)
        )
    except OrchestratorError as exc:
        _err(f"对账无法执行: {exc}")
        raise typer.Exit(code=2) from exc
    sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    if not out["passed"]:
        raise typer.Exit(code=2)


@v2_batch_app.command("register")
def register_cmd(
    batch_dir: Path = typer.Argument(
        ..., help="矿机批次目录（含 batch_report.json / specs/ / audits/）"
    ),
    registration_date: str = typer.Option(
        ..., "--registration-date", help="批次注册日（必须是每月 1 日，§6.4 冻结）"
    ),
    ledger: Path = typer.Option(
        ROOT / "reports" / "v2_global_trial_ledger.json", "--ledger",
        help="全局试验账本路径",
    ),
    out_dir: Path = typer.Option(
        ROOT / "reports" / "v2_batches", "--out-dir", help="批次描述符落盘目录"
    ),
    layer3_all_failed: bool = typer.Option(
        False, "--layer3-all-failed",
        help="上一批层③是否团灭（形态 B 归因输入；默认 false）",
    ),
) -> None:
    """冻结并注册一个层③批次（append-only）。退出码 0=已注册，2=被纪律拒绝。"""
    from quantbox.core.provenance import resolve_code_commit_str
    from quantbox.research.v2_batch_orchestrator import (
        OrchestratorError,
        register_batch,
    )
    from quantbox.research.v2_trial_ledger import GlobalTrialLedger

    batch_dir = Path(batch_dir)
    report_path = batch_dir / "batch_report.json"
    if not report_path.exists():
        _err(f"缺少矿机批次报告: {report_path}")
        raise typer.Exit(code=2)

    miner_report = _load_json(report_path)
    specs = {
        spec["spec_id"]: spec
        for spec in (_load_json(p) for p in sorted((batch_dir / "specs").glob("*.json")))
    }
    audits = [_load_json(p) for p in sorted((batch_dir / "audits").glob("*.json"))]
    if not audits:
        _err(f"批次没有层②审计制品: {batch_dir / 'audits'}")
        raise typer.Exit(code=2)

    try:
        doc = register_batch(
            audits,
            specs,
            miner_report=miner_report,
            generations_jsonl=batch_dir / "generations.jsonl",
            ledger=GlobalTrialLedger.load(ledger),
            registration_date=registration_date,
            frozen_parameters={
                "source_miner_batch": miner_report.get("batch_id"),
                "miner_stop_reason": miner_report.get("stop_reason"),
                "spec_gate_pass_rate": miner_report.get("spec_gate_pass_rate"),
                "near_duplicate_rate": miner_report.get("near_duplicate_rate"),
                # 生成器身份整段冻结进描述符（§12 小项「温度入批次描述符」）：
                # 模型/温度/top_p/seed/宪章 sha256/上下文预算/猎场/预算闸
                "generator": miner_report.get("generator"),
            },
            code_commit=resolve_code_commit_str(),
            batch_dir=out_dir,
            layer3_all_failed=layer3_all_failed or None,
        )
    except OrchestratorError as exc:
        _err(f"批次注册被拒: {exc}")
        raise typer.Exit(code=2) from exc
    sys.stdout.write(json.dumps(doc, ensure_ascii=False, indent=2, default=str) + "\n")


@v2_batch_app.command("status")
def status_cmd(
    program_start: str = typer.Option(
        "2026-09-01", "--program-start", help="程序起算日（批次 1 注册日）"
    ),
    today: str = typer.Option(..., "--today", help="判定基准日（ISO）"),
    batches_dir: Path = typer.Option(
        ROOT / "reports" / "v2_batches", "--batches-dir", help="批次描述符目录"
    ),
    miner_log_root: Path = typer.Option(
        ROOT / "reports" / "v2_miner_log", "--miner-log-root",
        help="挖矿日志根目录（零幸存连击的数据源：零幸存批次不注册，描述符里没有它）",
    ),
) -> None:
    """总止损状态（只读，不自动执行任何动作）。退出码 0=running，2=paused/concluded。"""
    from quantbox.research.v2_batch_orchestrator import (
        collect_batch_outcomes,
        program_status,
    )

    batches = [
        _load_json(p) for p in sorted(Path(batches_dir).glob("batch_*.json"))
    ]
    conclusion_path = Path(batches_dir) / "program_conclusion.json"
    user_conclusion = _load_json(conclusion_path) if conclusion_path.exists() else None
    out = program_status(
        batches,
        program_start=program_start,
        today=today,
        outcomes=collect_batch_outcomes(miner_log_root),
        user_conclusion=user_conclusion,
    )
    sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    if out["status"] != "running":
        raise typer.Exit(code=2)


@v2_batch_app.command("judge")
def judge_cmd(
    batch_descriptor: Path = typer.Argument(
        ..., help="批次描述符（reports/v2_batches/batch_<YYYYMM>.json）"
    ),
    specs_dir: Path = typer.Option(
        ..., "--specs-dir", help="矿机批次的 specs/ 目录（成员规格来源）"
    ),
    registration_as_of: str = typer.Option(
        "2026-07-12", "--registration-as-of",
        help="注册时冻结的历史 as_of（回测侧重跑用，保证逐位一致）",
    ),
    now_as_of: str = typer.Option(
        ..., "--now-as-of", help="当下 as_of（前瞻侧装载截断）"
    ),
    out_dir: Path = typer.Option(
        ROOT / "reports" / "v2_batches", "--out-dir", help="判决制品落盘目录"
    ),
) -> None:
    """层③一致性判决（逐成员）。退出码 0=全部判完，2=有成员不可测量。"""
    from quantbox.research.v2_batch_orchestrator import OrchestratorError, judge_layer3

    descriptor = _load_json(batch_descriptor)
    verdicts = []
    not_measurable = 0
    for member in descriptor.get("members") or []:
        spec_path = Path(specs_dir) / f"{member['spec_id']}.json"
        if not spec_path.exists():
            _err(f"缺少成员规格: {spec_path}")
            raise typer.Exit(code=2)
        try:
            verdict = judge_layer3(
                _load_json(spec_path),
                member=member,
                registration_as_of=registration_as_of,
                now_as_of=now_as_of,
            )
        except OrchestratorError as exc:
            _err(f"{member['spec_id']} 判决无法执行: {exc}")
            raise typer.Exit(code=2) from exc
        if verdict["verdict"] == "not_measurable":
            not_measurable += 1
        verdicts.append(verdict)

    doc = {
        "kind": "v2_layer3_batch_verdicts",
        "schema_version": 1,
        "batch_id": descriptor.get("batch_id"),
        "n_members": len(verdicts),
        "n_consistent": sum(1 for v in verdicts if v["verdict"] == "consistent"),
        "n_eliminated": sum(1 for v in verdicts if v["verdict"] == "eliminated"),
        "n_not_measurable": not_measurable,
        "verdicts": verdicts,
    }
    out = Path(out_dir) / f"layer3_{descriptor.get('batch_id')}.json"
    if out.exists():
        _err(f"{out} 已存在（判决制品 append-only，不覆写）")
        raise typer.Exit(code=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    sys.stdout.write(json.dumps(doc, ensure_ascii=False, indent=2, default=str) + "\n")
    if not_measurable:
        raise typer.Exit(code=2)
