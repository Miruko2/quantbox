"""qeval 研究评估子命令。

从 quantbox/cli.py 拆出：主 CLI 有 66 个命令 / 3400+ 行，A 股、Crypto、执行轨、
qeval 与运维命令混在一个上帝模块里。这里**只搬迁**，不改任何命令名、选项名和行为
（`tests/test_handoff_commands.py` 会盯着这一点）。

拆分方式沿用 `quantbox/cli_crypto_radar.py` 的先例：本模块自带 Typer 子应用与
Console，由 cli.py `add_typer` 注册，因此不产生循环导入。
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from quantbox.paths import DATA_DIR, REPORTS_DIR

console = Console()


qeval_app = typer.Typer(help="qeval - 防过拟合评估闭环(harness/前视自检/实验注册表/晋级判定)",
                        no_args_is_help=True)

def _load_config_file(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        console.print(f"[red]配置文件不存在: {path}[/red]")
        raise typer.Exit(code=2)
    return json.loads(p.read_text(encoding="utf-8"))

@qeval_app.command("run")
def qeval_run(
    config: str = typer.Option(..., help="实验配置 JSON 路径"),
    split: str = typer.Option("validation", help="train|validation|holdout"),
    seed: int = typer.Option(42),
    hypothesis: str = typer.Option("", help="一句话假设(记入实验注册表)"),
    family: str = typer.Option("", help="假设家族ID(小写ASCII slug; validation 必填并预登记)"),
    change: str = typer.Option("", help="改了什么(文件/因子/参数)"),
):
    """跑一个实验并自动对比冠军: 评估 -> 前视自检 -> 判定 -> 落盘注册表, 打印 JSON。"""
    from quantbox.research import harness, registry

    cfg = _load_config_file(config)
    if split == "holdout":
        console.print("[red]禁止用 qeval run 直接消费 holdout；请先 validation，再用 qeval holdout --exp。[/red]")
        raise typer.Exit(code=2)
    kind = cfg.get("kind", "screener")
    family_id = None
    if split == "validation":
        try:
            family_id = registry.validate_hypothesis_family_id(family)
            # 在评估开始前把冻结后的完整配置哈希登记到家族，构成真正的 pre-registration。
            cfg = harness.resolve_config(cfg)
            registry.register_hypothesis_family(
                family_id, kind, registry.config_hash(cfg), hypothesis=hypothesis,
            )
        except ValueError as exc:
            console.print(f"[red]假设家族预登记失败: {exc}[/red]")
            raise typer.Exit(code=2)
    result = harness.evaluate(cfg, split=split, seed=seed)
    cfg = result.pop("_resolved_config", cfg)

    champion = registry.get_champion(kind)
    n_trials = registry.distinct_trials(
        kind, extra_hash=result["config_hash"], extra_family_id=family_id,
    )
    verdict_info = harness.promotion_verdict_with_multiwindow(
        result, champion, n_trials, cfg, seed=seed,
    ) if split == "validation" else {
        "verdict": "n/a", "reason": f"split={split} 不做晋级判定", "deltas": {},
    }

    exp = {
        "hypothesis": hypothesis,
        "hypothesis_family_id": family_id,
        "change_summary": change,
        "config": cfg,
        "config_hash": result["config_hash"],
        "split_results": {split: result},
        "baseline_id": (champion or {}).get("id"),
        "deltas": verdict_info.get("deltas", {}),
        "verdict": verdict_info["verdict"],
        "verdict_reason": verdict_info["reason"],
        "n_trials_so_far": n_trials,
        "lookahead_passed": result["look_ahead"]["passed"],
    }
    path = registry.save_experiment(exp)
    console.print_json(data={"experiment_id": exp["id"], "split": split,
                             "hypothesis_family_id": family_id,
                             "primary": result["primary"],
                             "verdict": exp["verdict"], "reason": exp["verdict_reason"],
                             "deltas": exp["deltas"],
                             "lookahead_passed": exp["lookahead_passed"],
                             "metrics": result["metrics"],
                             "cost_stress": result["cost_stress"],
                             "multiwindow": (result.get("multiwindow") or {}).get("aggregate"),
                             "saved": str(path)})
    if exp["verdict"] == "reject":
        raise typer.Exit(code=3)

@qeval_app.command("fingerprint")
def qeval_fingerprint(
    kind: str = typer.Option("screener", help="screener|ml|crypto_strategy"),
    timeframe: str = typer.Option("4h", help="crypto 用; A股固定1d"),
):
    """打印当前本地数据指纹(可复现性护栏 P0-G)。换了数据→指纹变→旧回测结论失效。

    与冠军对比: 若冠军记录的 data_fingerprint 与当前不同, 说明冠军指标是在别版数据上算的。
    """
    from quantbox.research import harness, registry

    cfg = {"kind": kind, "timeframe": timeframe}
    index_data = None
    if kind in ("screener", "ml"):
        from quantbox.data import ashare
        idx = ashare.fetch_index_daily("sh000300", bars=1200)
        index_data = idx.get("close") if not idx.empty else None
    fp = harness.data_fingerprint(kind, cfg, index_data=index_data)
    champ = registry.get_champion("screener" if kind == "screener" else ("ml" if kind == "ml" else "crypto"))
    champ_fp = None
    if champ:
        cr = (champ.get("split_results") or {}).get("validation") or {}
        champ_fp = cr.get("data_fingerprint") or champ.get("data_fingerprint")
    stale = champ_fp is not None and (
        champ_fp.get("data_hash") != fp.get("data_hash")
        or champ_fp.get("event_weights_hash") != fp.get("event_weights_hash")
    )
    if champ is None:
        note = "当前无冠军"
    elif stale:
        note = "冠军是在不同关键输入数据或事件权重上算的, 指标失效, 需重跑"
    elif champ_fp is None:
        note = "冠军无指纹记录(晋级早于P0-G), 无法自动比对"
    else:
        note = "冠军关键输入数据与事件权重指纹均和当前一致"
    console.print_json(data={
        "current": fp,
        "champion_recorded": champ_fp,
        "champion_stale_vs_current": stale,
        "note": note,
    })

@qeval_app.command("regimes")
def qeval_regimes(
    config: str = typer.Option(..., help="实验配置 JSON 路径"),
    windows: int = typer.Option(4, help="回滚出的不重叠 validation 窗口数(不同 regime)"),
    seed: int = typer.Option(42),
):
    """多窗口(多 regime)稳健性审计: 同一 config 跨 N 个不重叠历史窗口评估, 看结论是否

    跨 regime 成立(单窗口过拟合的照妖镜)。纯诊断——不消费 holdout, 不写注册表, 不动冠军。
    退出码: cross_regime_robust=False -> 3(提醒该结论可能单 regime 过拟合)。
    """
    from quantbox.research import harness

    cfg = _load_config_file(config)
    rep = harness.evaluate_multiwindow(cfg, n_windows=windows, seed=seed)
    console.print_json(data=rep)
    if not rep["aggregate"].get("cross_regime_robust"):
        raise typer.Exit(code=3)

@qeval_app.command("index-rebalance")
def qeval_index_rebalance(
    start_year: int = typer.Option(2024, help="已核验官方 PDF 起始年份"),
    end_year: int = typer.Option(2026, help="已核验官方 PDF 结束年份"),
    refresh: bool = typer.Option(False, help="重新下载官网 PDF，不复用本地缓存"),
):
    """指数调样事件研究：官方公告日因果口径，按调样日聚类，不消费 holdout。

    预注册规则固定为公告后首个开盘买入、调样生效后的首个开盘退出、对冲各自目标
    指数并扣 A 股交易成本。事件名单只来自已核验的中证官方 PDF；不使用无法证明逐日
    准确的第三方历史成分快照。同一调样日先聚合再做统计，避免把数百只相关股票伪装成
    数百个独立样本。输出 research-only；即使通过也不会自动建策略或更新冠军。
    """
    from quantbox.research.index_rebalance import (
        build_official_events,
        evaluate_index_rebalance,
    )

    cache = DATA_DIR / "index_rebalance" / "official"
    events = build_official_events(
        cache, start_year=start_year, end_year=end_year, refresh=refresh,
    )
    report, observations, cycles = evaluate_index_rebalance(events)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"index_rebalance_{start_year}_{end_year}"
    event_path = REPORTS_DIR / f"{stem}_official_events.csv"
    obs_path = REPORTS_DIR / f"{stem}_observations.csv"
    cycle_path = REPORTS_DIR / f"{stem}_cycles.csv"
    report_path = REPORTS_DIR / f"{stem}_report.json"
    events.to_csv(event_path, index=False, encoding="utf-8-sig")
    observations.to_csv(obs_path, index=False, encoding="utf-8-sig")
    cycles.to_csv(cycle_path, index=False, encoding="utf-8-sig")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print_json(data={
        "verdict": report["verdict"],
        "reason": report["verdict_reason"],
        "coverage": report["coverage"],
        "primary": report["primary_clustered_by_effective_date"],
        "by_index": report["by_index_exploratory"],
        "hard_gate": report["hard_gate"],
        "saved": {
            "events": str(event_path), "observations": str(obs_path),
            "cycles": str(cycle_path), "report": str(report_path),
        },
    })
    if report["verdict"] == "reject":
        raise typer.Exit(code=3)

@qeval_app.command("etf-rotation")
def qeval_etf_rotation(
    strategy: str = typer.Option("risk_parity_trend", help="risk_parity_trend|dual_mom"),
    split: str = typer.Option("discovery", help="discovery|validation|holdout（holdout 默认封存）"),
    refresh: bool = typer.Option(False, help="从 Baostock/腾讯/东财刷新本地 data/etf/ 语料"),
    allow_holdout: bool = typer.Option(False, help="显式解锁 holdout（须用户明确批准）"),
    n_perm: int = typer.Option(200, help="时间置换检验次数（0 跳过）"),
    seed: int = typer.Option(42, help="置换随机种子"),
    signal_only: bool = typer.Option(False, help="只输出最新只读观察信号，不跑回测"),
):
    """预注册跨资产 A 股场内 ETF 策略研究（纯多头，零加密 N，holdout 默认封存）。"""
    from quantbox.data.etf import load_etf_corpus, sync_etf_universe
    from quantbox.research.etf_rotation import (
        HoldoutSealedError,
        current_live_signal,
        current_risk_parity_signal,
        evaluate_etf_risk_parity_trend,
        evaluate_etf_rotation,
    )

    if strategy not in ("risk_parity_trend", "dual_mom"):
        console.print(f"[red]未知 strategy={strategy!r}，只允许 risk_parity_trend|dual_mom[/red]")
        raise typer.Exit(code=2)

    if refresh:
        manifest = sync_etf_universe()
        console.print(f"[green]ETF 语料已更新，corpus_sha256={manifest['corpus_sha256'][:12]}[/green]")

    corpus = load_etf_corpus()
    if signal_only:
        sig = (
            current_risk_parity_signal(corpus)
            if strategy == "risk_parity_trend"
            else current_live_signal(corpus)
        )
        console.print_json(data=sig)
        return

    try:
        report = (
            evaluate_etf_risk_parity_trend(
                corpus, split=split, allow_holdout=allow_holdout, n_perm=n_perm, seed=seed
            )
            if strategy == "risk_parity_trend"
            else evaluate_etf_rotation(
                corpus, split=split, allow_holdout=allow_holdout, n_perm=n_perm, seed=seed
            )
        )
    except HoldoutSealedError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=4)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"etf_{strategy}_{split}_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print_json(data={**report, "saved": str(out_path)})
    if not report["all_gates_passed"]:
        raise typer.Exit(code=3)

@qeval_app.command("compare")
def qeval_compare(exp: str = typer.Option(..., help="实验 id")):
    """重新对比某实验的 validation 结果与当前冠军, 打印 deltas + verdict。"""
    from quantbox.research import harness, registry

    e = registry.load_experiment(exp)
    if e is None:
        console.print(f"[red]找不到实验: {exp}[/red]")
        raise typer.Exit(code=2)
    val = e.get("split_results", {}).get("validation")
    if val is None:
        console.print("[red]该实验无 validation 结果[/red]")
        raise typer.Exit(code=2)
    kind = e.get("config", {}).get("kind", "screener")
    objective = e.get("config", {}).get("objective", "ic")
    champion = registry.get_champion(kind)
    n_trials = registry.distinct_trials(
        kind, extra_hash=e.get("config_hash"), extra_family_id=e.get("hypothesis_family_id"),
    )
    info = harness.promote_or_reject(val, champion, n_trials, kind=kind, objective=objective)
    console.print_json(data={"experiment_id": exp, "verdict": info["verdict"],
                             "reason": info["reason"], "deltas": info["deltas"],
                             "champion_id": (champion or {}).get("id")})
    if info["verdict"] == "reject":
        raise typer.Exit(code=3)

@qeval_app.command("holdout")
def qeval_holdout(exp: str = typer.Option(..., help="实验 id(需先 run validation 且 verdict=needs_holdout)")):
    """消费一次 holdout(受文件锁), 打印最终判定; 通过则更新冠军。"""
    from quantbox.research import harness, registry

    e = registry.load_experiment(exp)
    if e is None:
        console.print(f"[red]找不到实验: {exp}[/red]")
        raise typer.Exit(code=2)
    val = e.get("split_results", {}).get("validation")
    if val is None:
        console.print("[red]该实验无 validation 结果, 不能直接上 holdout[/red]")
        raise typer.Exit(code=2)
    # holdout 是不可逆的一次性资源。不能只相信调用者按文档操作：实验必须仍然
    # 明确停在 needs_holdout，防止单窗/多窗已拒绝的实验绕过晋级裁判直接消费。
    if e.get("verdict") != "needs_holdout":
        console.print(
            f"[red]该实验当前 verdict={e.get('verdict')!r}，不是 needs_holdout；"
            "拒绝消费 holdout。请重新跑完整 validation 晋级流程。[/red]"
        )
        raise typer.Exit(code=4)
    cfg = e["config"]
    kind = cfg.get("kind", "screener")
    family_id = e.get("hypothesis_family_id")
    if not family_id:
        console.print("[red]该实验没有预登记 hypothesis_family_id，按新纪律禁止消费 holdout。[/red]")
        raise typer.Exit(code=4)
    try:
        family_id = registry.validate_hypothesis_family_id(family_id)
    except ValueError as exc:
        console.print(f"[red]实验的 hypothesis_family_id 无效: {exc}[/red]")
        raise typer.Exit(code=4)
    splits = harness.compute_splits(
        months=int(cfg.get("months", 12)),
        holdout_months=cfg.get("holdout_months", harness.DEFAULT_HOLDOUT_MONTHS),
        val_months=cfg.get("val_months", harness.DEFAULT_VAL_MONTHS),
        embargo_days=cfg.get("embargo_days", harness.DEFAULT_EMBARGO_DAYS),
        end=harness._natural_end(cfg),
    )
    expected_start, expected_end = (str(x.date()) for x in splits["holdout"])
    if not registry.holdout_window_matches(expected_start, expected_end):
        lock = registry.load_holdout_lock()
        console.print(
            "[red]holdout 锁窗口与本次评估不一致，拒绝消费："
            f"locked={lock.get('lock_start')}..{lock.get('lock_end')}, "
            f"expected={expected_start}..{expected_end}。请先人工审查并同步锁窗口。[/red]"
        )
        raise typer.Exit(code=4)
    try:
        hold = harness.evaluate(
            cfg, split="holdout",
            seed=e.get("split_results", {}).get("validation", {}).get("seed", 42),
            hypothesis_family_id=family_id,
        )
    except (RuntimeError, ValueError) as ex:
        console.print(f"[red]{ex}[/red]")
        raise typer.Exit(code=4)
    hold.pop("_resolved_config", None)

    hv = harness.holdout_verdict(
        hold, val, objective=cfg.get("objective", "ic"), kind=cfg.get("kind", "screener")
    )
    e["split_results"]["holdout"] = hold
    e["verdict"] = hv["verdict"]
    e["verdict_reason"] = hv["reason"]
    registry.save_experiment(e)

    if hv["verdict"] == "promote":
        registry.set_champion(kind, e)

    console.print_json(data={"experiment_id": exp, "hypothesis_family_id": family_id,
                             "verdict": hv["verdict"], "reason": hv["reason"],
                             "holdout_primary": hold["primary"], "validation_primary": val["primary"],
                             "holdout_lookahead_passed": hold["look_ahead"]["passed"]})
    if hv["verdict"] != "promote":
        raise typer.Exit(code=3)

@qeval_app.command("champion")
def qeval_champion(kind: str = typer.Option("screener", help="screener|ml|crypto")):
    """打印当前冠军指标。"""
    from quantbox.research import registry

    champ = registry.get_champion(kind)
    if champ is None:
        console.print_json(data={"kind": kind, "champion": None})
        raise typer.Exit(code=1)
    console.print_json(data={"kind": kind, "champion": champ})

@qeval_app.command("list")
def qeval_list(last: int = typer.Option(20), kind: str = typer.Option(None)):
    """列出最近实验(id/假设/verdict/主指标)。"""
    from quantbox.research import registry

    exps = registry.list_experiments(last=last, kind=kind)
    if not exps:
        console.print("[yellow]无实验记录[/yellow]")
        return
    table = Table(title=f"最近 {len(exps)} 个实验")
    for col in ["id", "kind", "假设", "verdict", "主指标", "领先"]:
        table.add_column(col, overflow="fold")
    for e in exps:
        val = e.get("split_results", {}).get("validation", {})
        table.add_row(
            e.get("id", "-"),
            e.get("config", {}).get("kind", "-"),
            (e.get("hypothesis") or "-")[:40],
            e.get("verdict", "-"),
            f"{val.get('primary'):+.4f}" if val.get("primary") is not None else "-",
            f"{e.get('deltas', {}).get('primary'):+.4f}" if e.get("deltas", {}).get("primary") is not None else "-",
        )
    console.print(table)

@qeval_app.command("smoke")
def qeval_smoke():
    """无视觉验证面板后端: 直接调路由函数打关键端点, 断言 schema。退出码非0=面板坏。"""
    from quantbox.web.smoke import run_smoke

    report = run_smoke()
    console.print_json(data=report)
    if not report["passed"]:
        raise typer.Exit(code=5)
