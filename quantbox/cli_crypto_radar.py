"""Crypto 启动雷达 CLI 子命令（只读；不读账户、不下单）。

从 quantbox/cli.py 拆出：主 CLI 曾达 155KB / 72 个命令，单文件里混着 A 股、
Crypto、执行轨、qeval 和运维命令，任何一处改动都要在上帝模块里翻找。这里只搬迁，
不改任何命令名、选项名和行为——`tests/test_handoff_commands.py` 会盯着这一点。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

console = Console()

crypto_radar_app = typer.Typer(
    help="只读 Crypto 启动雷达（公开低频行情；不读账户、不下单）",
    no_args_is_help=True,
)


@crypto_radar_app.command("run")
def crypto_radar_run(
    config: Path = typer.Option(
        None,
        help="版本化雷达配置；默认使用已提交的 crypto_radar_v1.json",
    ),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """运行一次按 UTC 闭合小时幂等的公开行情雷达。"""
    from quantbox.market.crypto_radar import DEFAULT_CONFIG_PATH, run_crypto_radar
    from quantbox.market.crypto_radar_forward import update_crypto_radar_forward

    report = run_crypto_radar(config_path=config or DEFAULT_CONFIG_PATH)
    forward = update_crypto_radar_forward()
    if json_output:
        console.print_json(json.dumps({"radar": report, "forward": forward}, ensure_ascii=False))
    else:
        coverage = report.get("coverage") or {}
        console.print(
            f"[bold]Crypto 启动雷达[/bold] {report.get('signal_bar_close')} "
            f"status={report.get('status')} "
            f"coverage={coverage.get('ohlcv_usable', 0)}/{coverage.get('selected_symbols', 0)} "
            f"calls={report.get('request_budget', {}).get('used', 0)}/"
            f"{report.get('request_budget', {}).get('limit', 0)}"
        )
        table = Table("排名", "Symbol", "状态", "得分", "1h", "4h", "24h", "量比")
        for row in report.get("rows", []):
            table.add_row(
                str(row.get("rank") or "-"),
                str(row.get("symbol") or "-"),
                str(row.get("state") or "-"),
                "-" if row.get("score") is None else f"{float(row['score']):.1f}",
                "-" if row.get("return_1h") is None else f"{float(row['return_1h']):+.2%}",
                "-" if row.get("return_4h") is None else f"{float(row['return_4h']):+.2%}",
                "-" if row.get("return_24h") is None else f"{float(row['return_24h']):+.2%}",
                "-" if row.get("volume_ratio") is None else f"{float(row['volume_ratio']):.2f}x",
            )
        console.print(table)
        console.print(
            f"[dim]report={str(report.get('report_sha256') or '')[:12]} "
            f"config={str(report.get('config_sha256') or '')[:12]} "
            f"universe={str(report.get('universe_sha256') or '')[:12]} · "
            "只读行情观察，不构成交易建议[/dim]"
        )
        ledger = forward.get("ledger") or {}
        outcomes = forward.get("outcomes") or {}
        console.print(
            f"[dim]forward={str(forward.get('summary_sha256') or '')[:12]} "
            f"events={ledger.get('events', 0)} "
            f"episodes={ledger.get('starting_episode_starts', 0)} "
            f"mature={outcomes.get('mature', 0)} pending={outcomes.get('pending', 0)} "
            f"maturity={forward.get('maturity', {}).get('status')}[/dim]"
        )
    if report.get("status") == "failed":
        raise typer.Exit(2)


@crypto_radar_app.command("track")
def crypto_radar_track(
    config: Path = typer.Option(
        None,
        help="版本化前向协议；默认使用已提交的 crypto_radar_forward_v1.json",
    ),
    no_refresh: bool = typer.Option(False, "--no-refresh", help="仅用现有缓存，不补采离开Top20的待结算币"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """增量写入不可变雷达事件与到期 outcome，并重建只读聚合。"""
    from quantbox.market.crypto_radar_forward import (
        DEFAULT_FORWARD_CONFIG_PATH,
        update_crypto_radar_forward,
    )

    summary = update_crypto_radar_forward(
        config_path=config or DEFAULT_FORWARD_CONFIG_PATH,
        refresh_caches=not no_refresh,
    )
    if json_output:
        console.print_json(json.dumps(summary, ensure_ascii=False))
        return
    ledger = summary.get("ledger") or {}
    outcomes = summary.get("outcomes") or {}
    console.print(
        f"[bold]Crypto 雷达前向追踪[/bold] status={summary.get('status')} "
        f"events={ledger.get('events', 0)} clusters={ledger.get('signal_time_clusters', 0)} "
        f"starting_episodes={ledger.get('starting_episode_starts', 0)} "
        f"mature={outcomes.get('mature', 0)} pending={outcomes.get('pending', 0)}"
    )
    console.print(
        f"[dim]summary={str(summary.get('summary_sha256') or '')[:12]} "
        f"config={str(summary.get('forward_config_sha256') or '')[:12]} · "
        "只做前向事实记录，不自动调参、不晋级、不下单[/dim]"
    )


@crypto_radar_app.command("replay")
def crypto_radar_replay(
    start: str = typer.Option(..., help="起始日期 (UTC)，如 2026-01-01 或 2026-01-01T00:00:00Z"),
    end: str = typer.Option(..., help="结束日期 (UTC，不含)，如 2026-07-01"),
    symbols: str = typer.Option(
        None,
        help="逗号分隔 symbol 列表；默认使用 20 个主流永续合约",
    ),
    config: Path = typer.Option(None, help="雷达配置；默认使用冻结的 crypto_radar_v1.json"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """在历史 1h K 线上重放冻结 v1 雷达配置，加速前向样本积累（研究用途）。

    不读账户、不下单、不修改实时事件、不消费 holdout。
    结果标记 source=historical_replay，不计入正式统计判定。
    """
    from quantbox.market.crypto_radar_replay import replay_from_cli

    summary = replay_from_cli(
        symbols=symbols,
        start=start,
        end=end,
        config_path=config or Path(__file__).resolve().parent / "production" / "configs" / "crypto_radar_v1.json",
    )
    if json_output:
        console.print_json(json.dumps(summary, ensure_ascii=False))
        return
    counts = summary.get("signal_counts", {})
    episodes = summary.get("episode_stats", {})
    window = summary.get("replay_window", {})
    console.print(
        f"[bold]Crypto 雷达历史重放[/bold] "
        f"{window.get('start', '?')} → {window.get('end', '?')} "
        f"({window.get('total_hours', 0)} 小时)"
    )
    console.print(
        f"  starting={counts.get('starting', 0)} "
        f"watch={counts.get('watch', 0)} "
        f"overheated={counts.get('overheated', 0)} "
        f"episode_starts={episodes.get('starting_episode_starts', 0)} "
        f"mature_T24={episodes.get('mature_t24_starting', 0)}"
    )
    mean_r = episodes.get("t24_net_return_mean")
    pos_r = episodes.get("t24_positive_ratio")
    if mean_r is not None:
        console.print(
            f"  T+24h 净收益均值={mean_r:+.4%} "
            f"正收益比例={pos_r:.1%}" if pos_r is not None else ""
        )
    console.print(
        f"[dim]replay={str(summary.get('replay_sha256') or '')[:12]} "
        f"config={str(summary.get('config_sha256') or '')[:12]} · "
        "历史重放仅供研究，不计入正式判定，不构成交易建议[/dim]"
    )


@crypto_radar_app.command("replay-analysis")
def crypto_radar_replay_analysis(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, help="输出 JSON 文件路径；默认仅打印"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """汇总分析已完成的回放结果，按 symbol/regime/时段/分数/量比分解。

    只读操作，不修改任何回放制品。结果仅供研究参考。
    """
    from quantbox.market.crypto_radar_replay_analysis import analysis_from_cli
    from quantbox.paths import REPORTS_DIR

    result = analysis_from_cli(
        reports_root=reports_root or REPORTS_DIR,
        output=output,
        json_output=json_output,
    )
    if json_output:
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    if result.get("status") == "no_data":
        console.print("[yellow]未找到回放数据。请先运行 crypto-radar replay。[/yellow]")
        return
    overall_t24 = (result.get("overall") or {}).get("T+24h", {})
    console.print(
        f"[bold]Crypto 回放汇总分析[/bold] "
        f"runs={len(result.get('run_ids', []))} "
        f"starting_signals={result.get('starting_with_mature_t24', 0)} "
        f"episode_starts={result.get('episode_starts', 0)}"
    )
    if overall_t24.get("n", 0) > 0:
        console.print(
            f"  T+24h: n={overall_t24['n']} "
            f"mean={overall_t24['mean']:+.4%} "
            f"median={overall_t24['median']:+.4%} "
            f"positive={overall_t24['positive_ratio']:.1%} "
            f"CI95=[{overall_t24['ci_95_lower']:+.4%}, {overall_t24['ci_95_upper']:+.4%}]"
        )
    # Regime breakdown summary
    regimes = (result.get("breakdowns_t24") or {}).get("by_regime", {})
    if regimes:
        parts = [f"{k}: {v.get('mean', 0):+.3%}(n={v.get('n', 0)})" for k, v in regimes.items()]
        console.print(f"  regime: {' | '.join(parts)}")
    console.print(
        f"[dim]sha={str(result.get('analysis_sha256') or '')[:12]} · "
        "仅供研究参考，不计入正式判定[/dim]"
    )


@crypto_radar_app.command("replay-consistency")
def crypto_radar_replay_consistency(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, help="输出 JSON 文件路径"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """校验回放信号与实时前向追踪的一致性（信号重叠率、分数偏差、收益相关性）。

    只读操作。需要先对实时期间运行过 replay 才有对比数据。
    """
    from quantbox.market.crypto_radar_replay_consistency import consistency_from_cli
    from quantbox.paths import REPORTS_DIR

    result = consistency_from_cli(
        reports_root=reports_root or REPORTS_DIR,
        output=output,
    )
    if json_output:
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    status = result.get("status", "")
    if status != "ok":
        console.print(f"[yellow]{result.get('message', status)}[/yellow]")
        return
    overlap = result.get("signal_overlap", {})
    score = result.get("score_consistency", {})
    outcome = result.get("outcome_comparison", {})
    console.print(
        f"[bold]Replay vs Live 一致性校验[/bold] "
        f"matched={overlap.get('matched', 0)} "
        f"overlap_rate={overlap.get('overlap_rate_vs_live', 0):.1%}"
    )
    if score:
        console.print(
            f"  分数: MAE={score.get('mean_abs_diff', '?')} "
            f"exact_match={score.get('exact_match_rate', 0):.1%} "
            f"(n={score.get('n', 0)})"
        )
    if outcome.get("matched_outcomes", 0) > 0:
        console.print(
            f"  T+24h收益: corr={outcome.get('return_correlation', '?')} "
            f"mean_diff={outcome.get('mean_return_diff', 0):+.4%} "
            f"(n={outcome['matched_outcomes']})"
        )
    console.print(
        f"[dim]sha={str(result.get('consistency_sha256') or '')[:12]} · "
        "只读校验，不构成交易建议[/dim]"
    )


@crypto_radar_app.command("replay-summary")
def crypto_radar_replay_summary(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, help="输出 JSON 文件路径"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """生成回放研究摘要：综合分解结果，描述 IID 区间方向并输出 v2 设计观察。

    只读、描述性，不做参数搜索，不构成交易建议。
    """
    from quantbox.market.crypto_radar_replay_analysis import generate_research_summary
    from quantbox.paths import REPORTS_DIR

    result = generate_research_summary(reports_root=reports_root or REPORTS_DIR)
    if output:
        from quantbox.market.crypto_radar_replay_analysis import _atomic_write_json
        _atomic_write_json(Path(output), result)
    if json_output:
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    if result.get("status") == "no_data":
        console.print("[yellow]未找到回放数据。[/yellow]")
        return
    overall = result.get("overall_t24", {})
    console.print(
        f"[bold]Crypto 回放研究摘要[/bold] "
        f"n={result.get('sample_size', 0)} "
        f"episodes={result.get('episode_starts', 0)} "
        f"verdict=[cyan]{result.get('verdict', '?')}[/cyan]"
    )
    console.print(
        f"  T+24h: mean={overall.get('mean', 0):+.4%} "
        f"pos_ratio={overall.get('positive_ratio', 0):.1%} "
        f"iid_direction={overall.get('iid_interval_direction', '?')}"
    )
    pos = result.get("descriptive_positive_conditions", [])
    neg = result.get("descriptive_negative_conditions", [])
    if pos:
        console.print(f"  [green]描述性偏正条件({len(pos)}):[/green]")
        for p in pos[:3]:
            console.print(f"    {p['dimension']}/{p['bucket']}: mean={p['mean']:+.4%} n={p['n']}")
    if neg:
        console.print(f"  [red]描述性偏负条件({len(neg)}):[/red]")
        for n_item in neg[:3]:
            console.print(f"    {n_item['dimension']}/{n_item['bucket']}: mean={n_item['mean']:+.4%} n={n_item['n']}")
    obs = result.get("v2_design_observations", [])
    if obs:
        console.print("  [dim]v2 观察:[/dim]")
        for o in obs:
            console.print(f"    · {o}")
    console.print(
        f"[dim]sha={str(result.get('summary_sha256') or '')[:12]} · "
        "仅供研究，不构成交易建议[/dim]"
    )


@crypto_radar_app.command("replay-report")
def crypto_radar_replay_report(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, "--output", "-o", help="输出 .md 文件路径；不指定则打印到终端"),
):
    """一键生成完整 Markdown 研究报告（含分解表格、v2 观察、方法论局限）。

    只读、描述性，不做参数搜索，不构成交易建议。
    """
    from quantbox.market.crypto_radar_replay_analysis import generate_markdown_report
    from quantbox.paths import REPORTS_DIR

    md = generate_markdown_report(reports_root=reports_root or REPORTS_DIR)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]报告已写入 {output}[/green]")
    else:
        console.print(md)


@crypto_radar_app.command("replay-filter")
def crypto_radar_replay_filter(
    spec: str = typer.Argument(..., help="筛选条件，如 'regime=btc_sideways,volume_ratio>=3.0,score>=70'"),
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, "--output", "-o", help="输出 .md 文件路径"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """多维交叉条件筛选：查看满足指定条件的信号子集表现（描述性，非参数优化）。

    支持条件：regime=, volume_ratio>=, score>=, symbol=, utc_hour>=, min_n=
    多条件用逗号分隔（AND 逻辑）。

    只读、描述性，不构成交易建议。
    """
    from quantbox.market.crypto_radar_replay_filter import (
        generate_filter_markdown,
        run_filter_analysis,
    )
    from quantbox.paths import REPORTS_DIR

    root = reports_root or REPORTS_DIR
    if json_output:
        result = run_filter_analysis(filter_spec=spec, reports_root=root)
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    md = generate_filter_markdown(filter_spec=spec, reports_root=root)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]筛选报告已写入 {output}[/green]")
    else:
        console.print(md)


@crypto_radar_app.command("replay-trend")
def crypto_radar_replay_trend(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, "--output", "-o", help="输出 .md 文件路径"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """时间趋势分析：月度/周度表现变化、趋势方向、稳定性评估。

    只读、描述性，不构成交易建议。
    """
    from quantbox.market.crypto_radar_replay_trend import (
        generate_trend_markdown,
        run_trend_analysis,
    )
    from quantbox.paths import REPORTS_DIR

    root = reports_root or REPORTS_DIR
    if json_output:
        result = run_trend_analysis(reports_root=root)
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    md = generate_trend_markdown(reports_root=root)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]趋势报告已写入 {output}[/green]")
    else:
        console.print(md)


@crypto_radar_app.command("replay-full-report")
def crypto_radar_replay_full_report(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, "--output", "-o", help="输出 .md 文件路径；不指定则打印到终端"),
):
    """一键生成综合研究报告（组合收益分解 + 风险回撤 + 时间趋势 + 执行摘要）。

    只读、描述性，不构成交易建议。
    """
    from quantbox.market.crypto_radar_replay_full_report import generate_full_report
    from quantbox.paths import REPORTS_DIR

    md = generate_full_report(reports_root=reports_root or REPORTS_DIR)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]综合报告已写入 {output}[/green]")
    else:
        console.print(md)


@crypto_radar_app.command("replay-features")
def crypto_radar_replay_features(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, "--output", "-o", help="输出 .md 文件路径"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """特征重要性分析：分数组件/量比/BTC趋势与T+24h收益的相关性。

    只读、描述性，不构成交易建议或参数推荐。
    """
    from quantbox.market.crypto_radar_replay_features import (
        generate_features_markdown,
        run_feature_analysis,
    )
    from quantbox.paths import REPORTS_DIR

    root = reports_root or REPORTS_DIR
    if json_output:
        result = run_feature_analysis(reports_root=root)
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    md = generate_features_markdown(reports_root=root)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]特征报告已写入 {output}[/green]")
    else:
        console.print(md)


@crypto_radar_app.command("replay-overlap")
def crypto_radar_replay_overlap(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, "--output", "-o", help="输出 .md 文件路径"),
    window_hours: int = typer.Option(4, help="聚集窗口大小（小时）"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """信号时间聚集分析：检测信号是市场级联动还是币种特异性。

    只读、描述性，不构成交易建议。
    """
    from quantbox.market.crypto_radar_replay_overlap import (
        generate_overlap_markdown,
        run_overlap_analysis,
    )
    from quantbox.paths import REPORTS_DIR

    root = reports_root or REPORTS_DIR
    if json_output:
        result = run_overlap_analysis(reports_root=root, window_hours=window_hours)
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    md = generate_overlap_markdown(reports_root=root, window_hours=window_hours)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]聚集报告已写入 {output}[/green]")
    else:
        console.print(md)


@crypto_radar_app.command("replay-drawdown")
def crypto_radar_replay_drawdown(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, "--output", "-o", help="输出 .md 文件路径"),
    rolling_window: int = typer.Option(30, help="滚动窗口大小（信号数）"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """回放风险/回撤分析：最大回撤、连续盈亏、滚动表现、分币种风险。

    只读、描述性，不构成交易建议。
    """
    from quantbox.market.crypto_radar_replay_drawdown import (
        generate_drawdown_markdown,
        run_drawdown_analysis,
    )
    from quantbox.paths import REPORTS_DIR

    root = reports_root or REPORTS_DIR
    if json_output:
        result = run_drawdown_analysis(reports_root=root, rolling_window=rolling_window)
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    md = generate_drawdown_markdown(reports_root=root, rolling_window=rolling_window)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]风险报告已写入 {output}[/green]")
    else:
        console.print(md)


@crypto_radar_app.command("replay-ablation")
def crypto_radar_replay_ablation(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, "--output", "-o", help="输出 .md 文件路径"),
    top_pct: float = typer.Option(0.25, help="Top 分位比例（默认 0.25 = 25%）"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """分数组件消融分析：去掉/加倍/减半各组件后排名质量变化。

    只读、描述性，不构成参数选择或交易建议。
    """
    from quantbox.market.crypto_radar_replay_ablation import (
        generate_ablation_markdown,
        run_ablation_analysis,
    )
    from quantbox.paths import REPORTS_DIR

    root = reports_root or REPORTS_DIR
    if json_output:
        result = run_ablation_analysis(reports_root=root, top_pct=top_pct)
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    md = generate_ablation_markdown(reports_root=root, top_pct=top_pct)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]消融报告已写入 {output}[/green]")
    else:
        console.print(md)


@crypto_radar_app.command("replay-v2-brief")
def crypto_radar_replay_v2_brief(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, "--output", "-o", help="输出 .md 文件路径"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """v2 设计简报：综合所有回放分析模块，输出结构化设计方向建议。

    只读、描述性，不构成参数选择或交易建议。
    """
    from quantbox.market.crypto_radar_replay_v2_brief import (
        generate_v2_brief_markdown,
        generate_v2_design_brief,
    )
    from quantbox.paths import REPORTS_DIR

    root = reports_root or REPORTS_DIR
    if json_output:
        result = generate_v2_design_brief(reports_root=root)
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    md = generate_v2_brief_markdown(reports_root=root)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]v2 设计简报已写入 {output}[/green]")
    else:
        console.print(md)


@crypto_radar_app.command("replay-horizon")
def crypto_radar_replay_horizon(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    output: Path = typer.Option(None, "--output", "-o", help="输出 .md 文件路径"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """多持有期对比：T+1h/4h/24h/72h 表现、排名质量、收益衰减。

    只读、描述性，不构成持有期选择或交易建议。
    """
    from quantbox.market.crypto_radar_replay_horizon import (
        generate_horizon_markdown,
        run_horizon_analysis,
    )
    from quantbox.paths import REPORTS_DIR

    root = reports_root or REPORTS_DIR
    if json_output:
        result = run_horizon_analysis(reports_root=root)
        console.print_json(json.dumps(result, ensure_ascii=False))
        return
    md = generate_horizon_markdown(reports_root=root)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]持有期报告已写入 {output}[/green]")
    else:
        console.print(md)


@crypto_radar_app.command("forward-progress")
def crypto_radar_forward_progress(
    reports_root: Path = typer.Option(None, help="报告根目录；默认使用项目 REPORTS_DIR"),
    json_output: bool = typer.Option(False, "--json", help="输出完整 JSON"),
):
    """前向管道成熟度进度：门槛进度条、预计达标日期、健康状态。

    只读，不触发任何计算或网络请求。
    """
    from quantbox.market.crypto_forward_progress import (
        compute_forward_progress,
        format_forward_progress,
    )
    from quantbox.paths import REPORTS_DIR

    root = reports_root or REPORTS_DIR
    progress = compute_forward_progress(reports_root=root)
    if json_output:
        console.print_json(json.dumps(progress, ensure_ascii=False))
    else:
        console.print(format_forward_progress(progress))
