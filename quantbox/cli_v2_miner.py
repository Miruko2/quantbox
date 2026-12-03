# -*- coding: utf-8 -*-
"""v2 矿机（层①）CLI。

只读交易所公开数据 + 调用本地 LLM 端点；不读账户、不下单、不改冻结协议。
批次制品落在 reports/v2_miner_log/batch_<ts>/（generations.jsonl / 规格 /
层②审计 / batch_report.json）。dry-run 全程离线且用隔离临时目录，
绝不触碰真实账本（校准探针污染教训，提案 §11.1 amendments）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from quantbox.paths import ROOT

v2_miner_app = typer.Typer(
    help="v2 矿机（层① 想法矿）：本地 LLM 无状态生成循环 + 层②评估 + 账本登记"
)

_console_err = lambda msg: print(msg, file=sys.stderr)  # noqa: E731


@v2_miner_app.command("run-batch")
def run_batch_cmd(
    config: Path = typer.Option(
        ROOT / "configs" / "miner_config.json", "--config", "-c",
        help="矿机配置 JSON（base_url/预算闸/上下文预算）",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="离线自测试：假客户端 + 隔离临时账本/日志，不触网不触真账本",
    ),
) -> None:
    """跑一个挖矿批次（生成 -> 规格闸 -> 换皮检查 -> 层② -> 账本）。

    退出码：0=批次完整跑完（无论有无幸存者，判决在 batch_report.json）；
    2=配置/宪章错误或 LLM 端点连续不可用（批次未完整）。
    """
    from quantbox.research.v2_miner import (
        MinerConfigError,
        load_miner_config,
        run_batch,
    )

    try:
        cfg = load_miner_config(config)
    except MinerConfigError as exc:
        _console_err(f"矿机配置错误: {exc}")
        raise typer.Exit(code=2) from exc

    report = run_batch(cfg, dry_run=dry_run)
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n")
    if report["stop_reason"] == "llm_unavailable":
        raise typer.Exit(code=2)
