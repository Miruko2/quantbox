"""quantbox 命令行入口

用法示例:
  python -m quantbox.cli update --market crypto --symbols "BTC/USDT,ETH/USDT" --timeframe 1d
  python -m quantbox.cli update --market ashare --symbols "600519,300750"
  python -m quantbox.cli backtest --market crypto --symbols "BTC/USDT,ETH/USDT" --strategy momentum_rotation
  python -m quantbox.cli backtest --market ashare --symbols "600519,300750" --strategy trend_follow
  python -m quantbox.cli screen --top 20
  python -m quantbox.cli paper --symbols "BTC/USDT" --strategy dual_ma --timeframe 1h
"""

from __future__ import annotations

import json
import os as _os
import sys
from datetime import date as _date, datetime, time as _clock_time, timedelta, timezone
from pathlib import Path

if __name__ == "__main__" and tuple(sys.argv[1:3]) in {
    ("perp-data", "okx-micro-watch"), ("perp-data", "okx-micro-audit"),
}:
    from quantbox.cli_okx_micro import main as _okx_micro_main
    raise SystemExit(_okx_micro_main(sys.argv[2:]))

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from quantbox.core.models import Market
from quantbox.data.universe import expand_symbols
from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.cli_crypto_radar import crypto_radar_app
from quantbox.cli_data_ops import (
    corpus_ledger_app,
    data_archive_app,
    data_sync_app,
    hypothesis_app,
    trading_calendar_app,
)
from quantbox.cli_perp_data import perp_data_app
from quantbox.cli_perp_demo import register as _register_perp_demo
from quantbox.cli_qeval import qeval_app
from quantbox.cli_v2_batch import v2_batch_app
from quantbox.cli_v2_validation import v2_validation_app
from quantbox.cli_v2_paper import v2_paper_app
from quantbox.cli_v2_miner import v2_miner_app
from quantbox.cli_etf_paper import etf_paper_app
from quantbox.cli_shared import _parse_params, _parse_symbols
from quantbox.strategies import STRATEGIES

# Windows GBK 控制台下中文/百分号等输出乱码, 入口处把 stdout/stderr 切到 UTF-8。
# Python 3.13 的 TextIOWrapper.reconfigure 直接支持, errors="replace" 防御性兜底。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

app = typer.Typer(help="quantbox - 轻量级多市场量化工具箱", no_args_is_help=True)
console = Console()

# Crypto 雷达子命令已拆到 quantbox/cli_crypto_radar.py（见该文件头部说明）。
app.add_typer(crypto_radar_app, name="crypto-radar")

DATA_ROOT = DATA_DIR
REPORT_ROOT = REPORTS_DIR


def _data_store():
    from quantbox.data.store import DataStore
    return DataStore(DATA_ROOT)


@app.command()
def update(
    market: str = typer.Option(..., help="crypto 或 ashare"),
    symbols: str = typer.Option(..., help="逗号分隔, 如 'BTC/USDT,ETH/USDT' 或 '600519,300750'"),
    timeframe: str = typer.Option("1d", help="K线周期(A股仅支持1d)"),
    years: float = typer.Option(3.0, help="首次下载的历史年数"),
):
    """下载/增量更新历史K线到本地parquet"""
    mkt = Market(market)
    store = _data_store()
    start = datetime.now() - timedelta(days=int(years * 365))
    console.print(f"[bold]更新 {mkt.value} 数据: {symbols} @ {timeframe}[/bold]")
    store.update_many(mkt, _parse_symbols(symbols, market), timeframe, start)
    console.print("[green]完成[/green]")


@app.command("update-pool")
def update_pool(
    market: str = typer.Option("ashare", help="crypto 或 ashare"),
    timeframe: str = typer.Option("1d", help="K线周期(A股仅 1d)"),
    years: float = typer.Option(8.0, help="目标历史深度(年); 已达标的标的会被跳过"),
    symbols: str = typer.Option(None, help="逗号分隔; 不填=已缓存的全部该市场标的(回测池)"),
    save_every: int = typer.Option(1, help="每 N 个标的落一次进度清单(默认每个都落, 最安全)"),
):
    """断点续连地批量深挖回测池历史K线到本地 parquet(全部落在仓库 data/, 不碰 C:)。

    断点续连机制: 进度清单 data/_download_manifest_<market>_<tf>.json 作为检查点, 每个标的
    处理完即落盘。重跑时——已达目标深度(done)或数据源已到头(capped)的标的直接跳过, 只有
    上次失败(failed)的才重试。任何时刻 Ctrl-C 中断都安全, 再跑接着来。
    """
    mkt = Market(market)
    store = _data_store()
    target_start = datetime.now() - timedelta(days=int(years * 365))
    target_ts = pd.Timestamp(target_start.date())
    tol = pd.Timedelta(days=45)  # IPO/停牌容差: 最早日期在目标+45天内即视为已达标

    # ---- 池子: 显式列表 或 已缓存的全部该市场标的 ----
    if symbols:
        pool = _parse_symbols(symbols, market)
    else:
        folder = DATA_ROOT / mkt.value
        pool = []
        for f in sorted(folder.glob(f"*_{timeframe}.parquet")):
            stem = f.stem.rsplit("_", 1)[0]
            pool.append(stem.replace("_", "/") if mkt == Market.CRYPTO else stem)
    if not pool:
        console.print(f"[yellow]池子为空(data/{mkt.value}/ 下无 *_{timeframe}.parquet, 也未指定 --symbols)[/yellow]")
        raise typer.Exit(code=1)

    man_path = DATA_ROOT / f"_download_manifest_{mkt.value}_{timeframe}.json"
    manifest: dict = {}
    if man_path.exists():
        try:
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 清单损坏不阻断, 从头重建(靠 parquet 兜底)
            manifest = {}

    def _save_manifest():
        man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    def _deep_enough(rec: dict) -> bool:
        # done=已达目标深度; capped=数据源已到头(再拉也不会更早)。两者都跳过。
        if rec.get("status") == "capped":
            return True
        if rec.get("status") == "done" and rec.get("start"):
            return pd.Timestamp(rec["start"]) <= target_ts + tol
        return False

    n = len(pool)
    console.print(f"[bold]深挖 {mkt.value} 回测池: {n} 标的 @ {timeframe}, 目标 {years:g} 年"
                  f"(≥ {target_ts.date()})[/bold]")
    done = capped = failed = skipped = 0
    for i, sym in enumerate(pool, 1):
        rec = manifest.get(sym)
        if rec and _deep_enough(rec):
            skipped += 1
            continue
        try:
            df = store.update(mkt, sym, timeframe, start=target_start)
            if df is None or df.empty:
                manifest[sym] = {"status": "failed", "error": "empty", "ts": datetime.now().isoformat(timespec="seconds")}
                failed += 1
            else:
                start0 = df.index[0]
                status = "done" if pd.Timestamp(start0) <= target_ts + tol else "capped"
                manifest[sym] = {"status": status, "bars": int(len(df)),
                                 "start": str(pd.Timestamp(start0).date()),
                                 "end": str(pd.Timestamp(df.index[-1]).date()),
                                 "ts": datetime.now().isoformat(timespec="seconds")}
                done += status == "done"
                capped += status == "capped"
        except Exception as exc:  # noqa: BLE001 单标的失败不中断批量
            manifest[sym] = {"status": "failed", "error": str(exc)[:200],
                             "ts": datetime.now().isoformat(timespec="seconds")}
            failed += 1
        if i % max(save_every, 1) == 0 or i == n:
            _save_manifest()
        if i % 25 == 0 or i == n:
            console.print(f"  进度 {i}/{n} | done={done} capped={capped} failed={failed} skipped={skipped}")
    _save_manifest()
    console.print(f"[green]完成[/green] done={done} capped(源到头)={capped} failed={failed} "
                  f"skipped(已达标)={skipped} | 清单: {man_path.name}")
    if failed:
        console.print(f"[yellow]{failed} 个失败——重跑本命令会只重试它们(断点续连)[/yellow]")


@app.command("backfill-delisted")
def backfill_delisted(
    since: str = typer.Option("2024-01-01", help="只回填该日期之后退市的股(与回测窗口重叠才有意义)"),
    years: float = typer.Option(8.0, help="每只回填的目标历史深度(年)"),
    force: bool = typer.Option(False, help="已缓存也重新拉取(默认跳过已缓存)"),
):
    """回填已退市A股历史日线到 data/ashare/, 追溯消除回测幸存者偏差(不碰 C:)。

    回测池默认只含"今天还活着"的股票, 历史退市股不可回溯=幸存者偏差(靠只挑幸存者虚高)。
    本命令把 since 之后退市的A股(自动剔除B股/北交所)历史补进池子, 让现有回测窗口立刻更干净——
    比每日 PIT 快照往前积累快得多(追溯修复 vs 往前积累)。退市股数据不再变化, 已缓存的默认
    跳过(断点续连: 重跑会重试上次失败/未缓存的)。回填后请先 `qeval fingerprint` 记录新数据指纹。
    """
    from quantbox.data import ashare

    store = _data_store()
    cutoff = pd.Timestamp(since)
    dl = ashare.fetch_delisted()
    if dl.empty:
        console.print("[red]退市股列表不可用(数据源被拦截?), 请检查网络/代理后重试[/red]")
        raise typer.Exit(code=1)

    # A股前缀过滤: 只留主板/中小板/创业板/科创板, 自动剔除 B股(900/200)与北交所(8xx/4xx/920)
    A_PREFIX = {"600", "601", "603", "605", "688", "000", "001", "002", "003", "300", "301"}
    sub = dl[(dl["delist_date"] >= cutoff) & (dl["symbol"].str[:3].isin(A_PREFIX))]
    codes = sorted(set(sub["symbol"]))
    if not codes:
        console.print(f"[yellow]{since} 之后无符合条件的退市A股[/yellow]")
        raise typer.Exit(code=0)

    cached = {f.stem.rsplit("_", 1)[0] for f in (DATA_ROOT / "ashare").glob("*_1d.parquet")}
    todo = [c for c in codes if force or c not in cached]
    target_start = datetime.now() - timedelta(days=int(years * 365))
    console.print(f"[bold]回填退市A股(退市日 >= {since}): 共 {len(codes)} 只, "
                  f"已缓存 {len(codes) - len(todo)}, 待回填 {len(todo)}[/bold]")
    if not todo:
        console.print("[green]全部已在缓存, 无需回填[/green]")
        raise typer.Exit(code=0)

    done = fail = 0
    for i, sym in enumerate(todo, 1):
        try:
            df = store.update(Market("ashare"), sym, "1d", start=target_start)
            if df is None or df.empty:
                fail += 1
            else:
                done += 1
        except Exception:  # noqa: BLE001 单标的失败不中断批量(重跑会重试)
            fail += 1
        if i % 10 == 0 or i == len(todo):
            console.print(f"  进度 {i}/{len(todo)} done={done} fail={fail}")
    console.print(f"[green]回填完成[/green] done={done} fail={fail}. "
                  f"重跑回测前先 `qeval fingerprint --kind screener` 记录新数据指纹。")
    if fail:
        console.print(f"[yellow]{fail} 只失败(退市股某些数据源可能无历史)——重跑会只重试未缓存的[/yellow]")


@app.command()
def backtest(
    market: str = typer.Option(..., help="crypto 或 ashare"),
    symbols: str = typer.Option(..., help="逗号分隔的标的列表"),
    strategy: str = typer.Option("dual_ma", help=f"策略: {list(STRATEGIES)}"),
    timeframe: str = typer.Option("1d"),
    cash: float = typer.Option(100_000.0, help="初始资金"),
    params: str = typer.Option(None, help='策略参数JSON, 如 \'{"fast":10,"slow":30}\''),
    start: str = typer.Option(None, help="回测开始日期 YYYY-MM-DD"),
    leverage: float = typer.Option(1.0, help="杠杆倍数(>1时启用期货模式: 双向持仓/保证金/强平, 仅crypto)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="打印每笔成交"),
):
    """运行回测(数据不足时自动下载)"""
    from quantbox.engine.backtest import BacktestEngine

    mkt = Market(market)
    store = _data_store()
    symbol_list = _parse_symbols(symbols, market)

    data = {}
    for sym in symbol_list:
        df = store.load(mkt, sym, timeframe)
        if df is None or df.empty:
            console.print(f"{sym}: 本地无缓存, 自动下载...")
            df = store.update(mkt, sym, timeframe)
        if df is None or df.empty:
            console.print(f"[red]{sym}: 无数据, 跳过[/red]")
            continue
        if start:
            df = df.loc[start:]
        data[sym] = df

    if not data:
        raise typer.Exit(code=1)

    strat_cls = STRATEGIES[strategy]
    strat = strat_cls(_parse_params(params))
    engine = BacktestEngine(
        data, strat, mkt, initial_cash=cash, verbose=verbose, leverage=leverage
    )
    mode = f" | {leverage:g}x杠杆(期货)" if engine.futures else ""
    console.print(f"[bold]回测 {strategy} | {list(data)} | {len(engine.timeline)} bars{mode}[/bold]")
    result = engine.run()

    table = Table(title=f"回测结果 - {strategy}")
    table.add_column("指标")
    table.add_column("数值", justify="right")
    m = result.metrics
    rows = [
        ("初始资金", f"{m['initial_cash']:,.2f}"),
        ("期末权益", f"{m['final_equity']:,.2f}"),
        ("总收益率", f"{m['total_return']:.2%}"),
        ("年化收益率", f"{m['cagr']:.2%}"),
        ("最大回撤", f"{m['max_drawdown']:.2%}"),
        ("夏普比率", f"{m['sharpe']:.2f}"),
        ("交易次数", f"{m['num_trades']:.0f}"),
        ("胜率", f"{m['win_rate']:.2%}"),
        ("总手续费", f"{m['total_commission']:,.2f}"),
    ]
    if engine.futures:
        rows.append(("强平次数", f"{m.get('liquidations', 0):.0f}"))
        rows.append(("资金费合计", f"{m.get('funding_paid', 0):,.2f}"))
    for name, value in rows:
        table.add_row(name, value)
    console.print(table)

    # 保存权益曲线、交易明细与元信息(面板读取meta json)
    REPORT_ROOT.mkdir(exist_ok=True)
    tag = f"{strategy}_{mkt.value}_{datetime.now():%Y%m%d_%H%M%S}"
    result.equity.to_csv(REPORT_ROOT / f"{tag}_equity.csv")
    if not result.trades.empty:
        result.trades.to_csv(REPORT_ROOT / f"{tag}_trades.csv", index=False)
    meta = {
        "tag": tag,
        "strategy": strategy,
        "market": mkt.value,
        "symbols": list(data),
        "timeframe": timeframe,
        "params": _parse_params(params),
        "created_at": datetime.now().isoformat(),
        "metrics": result.metrics,
    }
    (REPORT_ROOT / f"{tag}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _plot_equity(result, REPORT_ROOT / f"{tag}_equity.png")
    console.print(f"报告已保存到 reports/{tag}_*")


def _plot_equity(result, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(10, 6), sharex=True, height_ratios=[3, 1]
        )
        ax1.plot(result.equity.index, result.equity.values, lw=1.2)
        ax1.set_title("Equity Curve")
        ax1.grid(alpha=0.3)
        dd = result.equity / result.equity.cummax() - 1
        ax2.fill_between(dd.index, dd.values, 0, color="tab:red", alpha=0.4)
        ax2.set_title("Drawdown")
        ax2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
    except ImportError:
        pass  # matplotlib未安装时跳过绘图


def _fmt_pct(v, signed: bool = False) -> str:
    if v is None or pd.isna(v):
        return "-"
    return f"{v:+.0%}" if signed else f"{v:.0%}"


@app.command("snapshot-pit")
def snapshot_pit():
    """轻量落一张当日 PIT 快照(全市场 spot + 风险过滤), 供无幸存者偏差回测积累点时数据。

    比完整 screen 快得多、网络故障点少, 适合每日定时任务无人值守调用。
    快照存 data/pit/spot_YYYYMMDD.parquet(同日覆盖)。退出码: 0=成功, 1=快照不可用。
    """
    from quantbox.screener.ashare_screener import AShareScreener

    store = _data_store()
    screener = AShareScreener(store)
    res = screener.snapshot_pit()
    if not res.get("ok"):
        console.print(f"[red]PIT快照未落盘: {res.get('reason', 'unknown')}[/red]")
        raise typer.Exit(code=1)
    console.print(
        f"[green]PIT快照已落盘[/green]: {res['date']} "
        f"(全市场 {res['universe']} 只, 通过风控 {res['passed']} 只) -> {res['path']}"
    )


@app.command("backfill-events")
def backfill_events_cmd(
    years: float = typer.Option(3.0, help="目标事件历史深度(年); 默认3年, 体积通常<1MB"),
    force: bool = typer.Option(False, help="忽略进度清单, 强制重拉所有分块"),
    sources: str = typer.Option(
        None,
        help="逗号分隔源子集: holder,buyback,forecast,research,lhb,block,release; 默认全部7类",
    ),
):
    """断点续连回填可回溯事件深史到 data/events/(全部落 F 盘仓库 data/, 不碰 C:)。

    价量已深挖约8年, 但回测事件默认只有~15个月。本命令把增减持/回购/预告/调研/大宗/
    解禁/龙虎榜机构往更早拉深, 进度清单 data/events/_backfill_manifest.json 作检查点,
    重跑跳过已 done 的分块只重试 failed。临时目录钉到 data/_tmp, 避免落到 C:\\Users。
    回填后回测/ML 会优先读 data/events/hist_events.parquet; 请先 qeval fingerprint。
    """
    from quantbox.data.event_history import BACKFILL_SOURCES, backfill_events, hist_coverage

    srcs = BACKFILL_SOURCES
    if sources:
        srcs = tuple(s.strip() for s in sources.split(",") if s.strip())
        bad = [s for s in srcs if s not in BACKFILL_SOURCES]
        if bad:
            console.print(f"[red]未知源: {bad}; 可选 {list(BACKFILL_SOURCES)}[/red]")
            raise typer.Exit(code=1)

    console.print(f"[bold]事件深史回填 → {DATA_ROOT / 'events'} (years={years:g})[/bold]")
    if not str(DATA_ROOT.resolve()).upper().startswith("F:"):
        console.print(
            f"[yellow]警告: DATA_DIR 不在 F: ({DATA_ROOT.resolve()}) — "
            f"请确认不是 C 盘后再继续[/yellow]"
        )

    res = backfill_events(
        years=years,
        data_root=DATA_ROOT,
        sources=srcs,
        force=force,
        verbose=True,
        log=lambda m: console.print(m),
    )
    console.print(
        f"[green]完成[/green] rows={res.rows} span={res.min_date}->{res.max_date} "
        f"size={res.bytes / 1024:.1f}KB | done_chunks={res.done_chunks} "
        f"failed={res.failed_chunks} incomplete={res.incomplete_chunks} "
        f"skipped={res.skipped_chunks}"
    )
    console.print(f"  文件: {res.path}")
    if res.failed_chunks:
        console.print(
            f"[yellow]{res.failed_chunks} 个分块失败——重跑本命令会只重试它们(断点续连)[/yellow]"
        )
    if res.incomplete_chunks:
        console.print(
            f"[yellow]{res.incomplete_chunks} 个分块覆盖不确定；不能作为严格 qeval 输入[/yellow]"
        )
    cov = hist_coverage(DATA_ROOT)
    console.print(
        f"  覆盖: {cov['rows']} 条 / {cov['n_symbols']} 股 / {cov['n_keys']} 信号类"
    )
    console.print("  下一步: `qeval fingerprint --kind screener` 记录新数据指纹")


@app.command("snapshot-events")
def snapshot_events_cmd():
    """轻量落一张当日可回溯事件归档到 data/events/daily/, 并并入深史。

    与 snapshot-pit 互补: PIT 存可交易池, 本命令存7类事件。适合每日定时任务。
    全部落 F 盘 data/; 空结果不落盘。退出码: 0=成功, 1=未落盘。
    """
    from quantbox.data.event_history import snapshot_events_daily

    if not str(DATA_ROOT.resolve()).upper().startswith("F:"):
        console.print(
            f"[yellow]警告: DATA_DIR 不在 F: ({DATA_ROOT.resolve()})[/yellow]"
        )
    res = snapshot_events_daily(data_root=DATA_ROOT, verbose=True)
    if not res.get("ok"):
        state = "已落部分快照" if res.get("written") else "未落盘"
        console.print(
            f"[red]事件日归档{state}: {res.get('reason', 'unknown')} "
            f"failures={res.get('failures')} source_status={res.get('source_status')}[/red]"
        )
        raise typer.Exit(code=1)
    console.print(
        f"[green]事件日归档已落盘[/green]: {res['date']} "
        f"{res['rows']} 条 / {res['n_keys']} 类 -> {res['path']}"
    )


@app.command()
def screen(
    top: int = typer.Option(None, help="输出前N名(不传则读quantbox_config.json, 默认20)"),
    pool: int = typer.Option(None, help="进入技术面分析的候选池大小(不传则读quantbox_config.json, 默认300)"),
    no_refresh: bool = typer.Option(False, help="只用本地缓存的日线, 不联网更新"),
    no_news: bool = typer.Option(False, help="跳过消息面拉取"),
    no_events: bool = typer.Option(False, help="跳过事件驱动信号(增持/回购/业绩预告等)"),
    all_tracks: bool = typer.Option(False, help="显示全部榜单(含已退役的综合榜legacy_combined)"),
    ai: bool = typer.Option(False, help="选股后自动做AI复核(需ai_config.json, 否则导出提示词)"),
):
    """A股每日选股: 主榜=聪明钱榜, 另含业绩预增/ML/技术启动榜(综合榜已退役, --all-tracks可见)"""
    from quantbox.screener.ashare_screener import AShareScreener, ScreenConfig
    from quantbox.config import get_config

    _cs = get_config().screen
    if top is None:
        top = _cs.top_n
    if pool is None:
        pool = _cs.candidate_pool

    store = _data_store()
    cfg = ScreenConfig(
        top_n=top, candidate_pool=pool,
        with_news=not no_news, with_events=not no_events,
    )
    screener = AShareScreener(store, cfg)
    result = screener.run(refresh_history=not no_refresh)

    if result.picks.empty and not any((t.get("rows") for t in result.tracks.values())):
        console.print("[yellow]今日无符合条件的股票[/yellow]")
        return

    # ---- 主榜: 聪明钱榜(=picks, B1起从综合榜退役) ----
    picks = result.picks
    # B4: 大盘 regime 红绿灯
    if result.regime and result.regime.get("state") and result.regime["state"] != "unknown":
        rg = result.regime
        rg_style = {"risk_on": "green", "neutral": "yellow", "risk_off": "red"}.get(rg["state"], "dim")
        console.print(f"[{rg_style}]大盘状态: {rg['state']} — {rg['advice']}[/{rg_style}]")
    if getattr(result, "regime_gate", "open") == "closed":
        console.print("[bold red]🚫 regime 闸门关闭: 大盘 risk_off(跌破MA200), 聪明钱策略空仓观望 "
                      "(建议仓位已归零, 榜单仅供大盘修复后参考)[/bold red]")
    if not picks.empty:
        has_news = "news_count" in picks.columns
        has_events = "event_tags" in picks.columns and picks["event_tags"].astype(str).str.len().sum() > 0
        weight_note = " · 权重已校准" if result.calibrated else ""
        has_action = "action" in picks.columns
        cols = ["代码", "名称", "现价", "得分", "事件", "位置", "RS"]
        if has_action:
            cols += ["操作建议"]
        cols += ["事件标签"]
        if has_news:
            cols += ["最新消息"]
        table = Table(title=f"聪明钱榜(主榜) Top {len(picks)} ({result.date:%Y-%m-%d}{weight_note})")
        for col in cols:
            table.add_column(col, overflow="fold")
        _act_style = {"短线关注": "cyan", "中线跟踪": "green", "观望": "dim", "回避": "red"}
        for _, r in picks.iterrows():
            row = [
                r["symbol"], r["name"], f"{r['close']:.2f}",
                f"{r['score']:.1f}",
                f"{r.get('event_score', 0):+.1f}",
                _fmt_pct(r.get("pos_250d")), _fmt_pct(r.get("rs20"), signed=True),
            ]
            if has_action:
                act = str(r.get("action") or "-")
                style = _act_style.get(act, "dim")
                row.append(f"[{style}]{act}[/{style}] {r.get('action_note', '')}")
            row.append(str(r.get("reasons", r.get("event_tags", "")) or ""))
            if has_news:
                row.append(str(r.get("latest_news", "") or ""))
            table.add_row(*row)
        console.print(table)

    # ---- 分道榜(legacy_combined 默认隐藏, --all-tracks 时显示) ----
    for key, spec in (
        ("tech", [("symbol", "代码"), ("name", "名称"), ("close", "现价"), ("score", "技术分"), ("pos_250d", "位置"), ("rs20", "RS"), ("action", "操作"), ("detail", "理由")]),
        ("smart", [("symbol", "代码"), ("name", "名称"), ("close", "现价"), ("score", "得分"), ("event_score", "事件分"), ("pos_250d", "位置"), ("rs20", "RS"), ("action", "操作"), ("detail", "事件标签")]),
        ("forecast", [("symbol", "代码"), ("name", "名称"), ("close", "现价"), ("ftype", "类型"), ("change_pct", "幅度%"), ("notice_date", "公告日"), ("pos_250d", "位置"), ("action", "操作")]),
        ("ml", [("symbol", "代码"), ("name", "名称"), ("close", "现价"), ("score", "ML分"), ("pos_250d", "位置"), ("rs20", "RS"), ("detail", "说明")]),
        # legacy_combined 默认隐藏, 由 --all-tracks 控制
        ("legacy_combined", [("symbol", "代码"), ("name", "名称"), ("close", "现价"), ("score", "总分"), ("tech_score", "技术"), ("event_score", "事件"), ("pos_250d", "位置"), ("rs20", "RS"), ("action", "操作"), ("detail", "理由"), ("event_tags", "事件标签")]),
    ):
        if key == "legacy_combined" and not all_tracks:
            continue
        tr = result.tracks.get(key)
        if not tr or not tr.get("rows"):
            continue
        table = Table(title=tr["title"])
        for _, label in spec:
            table.add_column(label, overflow="fold")
        for r in tr["rows"]:
            cells = []
            for field, _ in spec:
                v = r.get(field)
                if field in ("pos_250d", "rs20"):
                    cells.append(_fmt_pct(v, signed=(field == "rs20")))
                elif isinstance(v, float):
                    cells.append(f"{v:.2f}" if field == "close" else f"{v:g}")
                else:
                    cells.append(str(v if v is not None else ""))
            table.add_row(*cells)
        console.print(table)

    if result.radar and result.radar.get("failures"):
        console.print(f"[dim]事件源失败(已跳过): {', '.join(result.radar['failures'])}[/dim]")

    REPORT_ROOT.mkdir(exist_ok=True)
    out = REPORT_ROOT / f"screen_{result.date:%Y%m%d}.md"
    out.write_text(result.to_markdown(), encoding="utf-8")
    (REPORT_ROOT / f"screen_{result.date:%Y%m%d}.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    console.print(f"报告已保存: {out}  (面板'A股选股'页可切换四榜)")

    if ai:
        _run_ai_review(result.to_dict())


@app.command("ashare-observe")
def ashare_observe(
    date: str = typer.Option(None, help="目标交易日 YYYY-MM-DD; 默认今天(Asia/Shanghai)"),
    config: Path = typer.Option(None, help="冻结配置; 默认 production/configs/ashare_observer_v1.json"),
    force: bool = typer.Option(False, help="忽略幂等, 重跑并覆盖同日同配置 artifact"),
):
    """固定配置A股每日观察: 校验PIT/事件快照 -> 跑冻结screen -> 原子发布观察报告+状态。

    只用已提交的冻结配置; 不调参/不训练/不消费holdout/不下单。空榜单是合法结果;
    非交易日返回 skipped_non_trading_day; 数据源不确定则失败关闭。
    """
    from zoneinfo import ZoneInfo

    from quantbox.data import ashare
    from quantbox.production.ashare_observer import ObserverError, run_ashare_observation

    tz = ZoneInfo("Asia/Shanghai")
    now = datetime.now(tz)
    target = date or now.strftime("%Y-%m-%d")
    if config is None:
        config = Path(__file__).resolve().parent / "production" / "configs" / "ashare_observer_v1.json"

    readiness = ashare.ashare_market_readiness(target)

    def _screen_fn(cfg: dict) -> dict:
        from quantbox.screener.ashare_screener import AShareScreener, ScreenConfig

        sc = cfg["screen"]
        store = _data_store()
        scfg = ScreenConfig(
            top_n=int(sc["top_n"]), candidate_pool=int(sc["candidate_pool"]),
            with_news=bool(sc["with_news"]), with_events=bool(sc["with_events"]),
        )
        result = AShareScreener(store, scfg).run(refresh_history=True)
        return {"report": result.to_dict(), "markdown": result.to_markdown()}

    try:
        status = run_ashare_observation(
            date=target, config_path=config, screen_fn=_screen_fn,
            now=now,
            market_date=readiness.get("market_date"),
            market_status=readiness.get("status"),
            market_reason=readiness.get("reason"),
            market_details=readiness,
            force=force,
        )
    except ObserverError as exc:
        console.print(f"[red]观察流水线拒绝: {exc}[/red]")
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(status, ensure_ascii=False, indent=2))
    if status["status"] == "failed":
        raise typer.Exit(code=int(status.get("exit_code", 2)))


@app.command("ashare-observe-daily")
def ashare_observe_daily(
    config: Path = typer.Option(None, help="冻结配置; 默认 production/configs/ashare_observer_v1.json"),
    force: bool = typer.Option(False, help="忽略幂等, 重跑并覆盖同日同配置 artifact"),
    date: str = typer.Option(
        None,
        "--date",
        help="目标收盘日 YYYY-MM-DD; 仅允许当天或次日09:15前补跑最近已收盘交易日",
    ),
):
    """确定性每日编排(供 systemd oneshot): 日历/收盘数据双闸 -> PIT/事件快照 -> 固定观察。

    交易日由独立日历确认；计划交易日必须由新浪或东财至少一源给出当日有效沪深300收盘 bar，
    否则以 market_data_stale 失败并等待 timer 重试，不能冒充休市。真正非交易日 skipped 退 0。
    快照后观察器再次校验 sidecar 并失败关闭；只用冻结配置，不调参/不训练/不下单。
    幂等重试不重复抓数或重跑 screen。
    """
    from zoneinfo import ZoneInfo

    from quantbox.data import ashare
    from quantbox.data.event_history import snapshot_events_daily
    from quantbox.production.ashare_observer import (
        ObserverError,
        run_daily_observation,
        select_daily_observation_date,
    )
    from quantbox.screener.ashare_screener import AShareScreener, ScreenConfig

    tz = ZoneInfo("Asia/Shanghai")
    now = datetime.now(tz)
    if config is None:
        config = Path(__file__).resolve().parent / "production" / "configs" / "ashare_observer_v1.json"

    calendar = ashare.fetch_ashare_trade_dates() if (date is None and now.time() < _clock_time(9, 15)) else ()
    try:
        target = select_daily_observation_date(
            now=now,
            trade_dates=calendar,
            requested_date=date,
        )
    except ObserverError as exc:
        console.print(f"[red]每日观察编排拒绝: {exc}[/red]")
        raise typer.Exit(code=2) from exc
    readiness = ashare.ashare_market_readiness(target)
    target_dt = datetime.combine(_date.fromisoformat(target), _clock_time.min, tzinfo=tz)

    store = _data_store()

    def _pit_fn() -> object:
        return AShareScreener(store).snapshot_pit(snapshot_date=target_dt)

    def _events_fn() -> object:
        return snapshot_events_daily(data_root=DATA_ROOT, as_of=target_dt)

    def _screen_fn(cfg: dict) -> dict:
        sc = cfg["screen"]
        scfg = ScreenConfig(
            top_n=int(sc["top_n"]), candidate_pool=int(sc["candidate_pool"]),
            with_news=bool(sc["with_news"]), with_events=bool(sc["with_events"]),
        )
        result = AShareScreener(store, scfg).run(
            refresh_history=True,
            report_date=target_dt,
        )
        return {"report": result.to_dict(), "markdown": result.to_markdown()}

    def _track_fn(evaluation_as_of: str) -> dict:
        from quantbox.production.ashare_tracking import run_ashare_tracking

        return run_ashare_tracking(
            evaluation_as_of=evaluation_as_of,
            config_path=config,
            now=now,
            force=False,
        )

    try:
        status = run_daily_observation(
            config_path=config, screen_fn=_screen_fn,
            snapshot_pit_fn=_pit_fn, snapshot_events_fn=_events_fn,
            market_date=readiness.get("market_date"),
            market_status=readiness.get("status"),
            market_reason=readiness.get("reason"),
            market_details=readiness,
            now=now, force=force, date=target,
            track_outcomes_fn=_track_fn,
        )
    except ObserverError as exc:
        console.print(f"[red]每日观察编排拒绝: {exc}[/red]")
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(status, ensure_ascii=False, indent=2))
    if status["status"] == "failed":
        raise typer.Exit(code=int(status.get("exit_code", 2)))


def _run_ai_review(screen_data: dict) -> None:
    from quantbox.ai.review import review

    try:
        mode, out = review(screen_data, report_dir=REPORT_ROOT)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]AI复核失败: {exc}[/red]")
        return
    if mode == "api":
        console.print(f"[green]AI复核完成: {out}[/green]")
    else:
        console.print(
            f"[yellow]未配置ai_config.json, 已导出复核提示词: {out}\n"
            f"  可粘贴到任意聊天AI; 或创建ai_config.json后重跑 "
            f'(格式: {{"base_url": "https://api.deepseek.com", "api_key": "sk-...", "model": "deepseek-chat"}})[/yellow]'
        )


@app.command("ai-review")
def ai_review(
    date: str = typer.Option(None, help="选股报告日期YYYYMMDD, 默认最新一期"),
    config: str = typer.Option(None, help="OpenAI兼容API配置文件(默认仓库根 ai_config.json)"),
):
    """对已有选股报告做AI复核(利好出尽/信号质量/行业逻辑交叉核查)"""
    files = sorted(REPORT_ROOT.glob("screen_*.json"), reverse=True)
    if date:
        p = REPORT_ROOT / f"screen_{date}.json"
        if not p.exists():
            console.print(f"[red]{p} 不存在[/red]")
            raise typer.Exit(code=1)
    elif files:
        p = files[0]
    else:
        console.print("[red]没有选股报告, 先运行 screen[/red]")
        raise typer.Exit(code=1)
    console.print(f"复核报告: {p.name}")
    _run_ai_review(json.loads(p.read_text(encoding="utf-8")))


@app.command("exploratory-findings")
def exploratory_findings(
    json_out: bool = typer.Option(False, "--json", help="输出原始 JSON"),
    verify: bool = typer.Option(
        True, "--verify/--no-verify",
        help="核验被引用回测制品的 SHA256 与协议记录的 measured_facts",
    ),
):
    """只读: 探索性历史回测发现 + 可采信性裁定。

    记录本次修掉指数窗口缺陷后跑出的历史回测结果, 并冻结"为什么它还不能用来退役
    冻结主配置"的裁定, 以及一个尚未运行的确认性预测。不改配置、不晋级、不下单。
    """
    import json as _json

    from quantbox.research.exploratory_findings import (
        ExploratoryFindingsError, findings_payload,
    )

    try:
        payload = findings_payload(verify=verify)
    except ExploratoryFindingsError as exc:
        console.print(f"[red]探索性发现协议 fail-closed: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    if json_out:
        console.print_json(_json.dumps(payload, ensure_ascii=False))
        return

    console.print(f"[bold]{payload['protocol_id']}[/bold] "
                  f"sha={payload['protocol_sha256'][:12]} status={payload['status']}")
    console.print(f"不修改: {', '.join(payload['does_not_modify'])}")

    if verify:
        arts = payload["artifact_verification"]
        bad = [a for a in arts if a["status"] != "match"]
        style = "green" if not bad else "red"
        console.print(f"\n[{style}]制品核验: "
                      f"{len(arts) - len(bad)}/{len(arts)} 匹配[/{style}]")
        for a in arts:
            mark = "OK" if a["status"] == "match" else a["status"].upper()
            console.print(f"  [{mark}] {a['label']}: {a['path']}")
        mf = payload["measured_facts_verification"]
        style = "green" if mf["verdict"] == "matches" else "red"
        console.print(f"[{style}]measured_facts 复核: {mf['verdict']}"
                      f"（{mf['checked']} 项）[/{style}]")
        for d in mf["drift"][:10]:
            console.print(f"    [red]{d}[/red]")

    console.print("\n[bold]发现[/bold]")
    for f in payload["findings"]:
        console.print(f"  · [cyan]{f['id']}[/cyan]")
        console.print(f"      {f['statement']}")
        for key in ("caveat", "why_it_matters", "note"):
            if f.get(key):
                console.print(f"      [yellow]{key}:[/yellow] {f[key]}")

    adm = payload["admissibility"]
    console.print(f"\n[bold red]可采信性裁定: {adm['verdict']}[/bold red] "
                  f"(under {adm['under_protocol']})")
    for r in adm["reasons"]:
        console.print(f"  - {r}")
    console.print("[bold]可用于[/bold]")
    for r in adm["what_it_IS_admissible_for"]:
        console.print(f"  + {r}")

    pred = payload["prediction"]
    console.print(f"\n[bold]预注册确认性预测[/bold]（registered_at="
                  f"{pred['registered_at']}, not_yet_run={pred['not_yet_run']}）")
    console.print(f"  {pred['prediction']}")
    for k, v in pred["decision_mapping"].items():
        console.print(f"  · [cyan]{k}[/cyan] -> {v}")

    if payload["open_questions"]:
        console.print("\n[bold]未决问题[/bold]")
        for q in payload["open_questions"]:
            console.print(f"  · [cyan]{q['id']}[/cyan] ({q['status']})")
            console.print(f"      {q['detail']}")


@app.command("event-semantics")
def event_semantics(
    json_out: bool = typer.Option(False, "--json", help="输出原始 JSON"),
    verify: bool = typer.Option(
        True, "--verify/--no-verify",
        help="用真实 hist_events.parquet 复核协议记录的 measured_facts",
    ),
):
    """只读: 事件 known_at 口径披露（用户 2026-07-27 选定方案 b）。

    披露回测与生产之间已知的事件口径差异。它不改变任何计算, 也不授予任何晋级资格。
    """
    import json as _json

    from quantbox.research.event_semantics import (
        EventSemanticsError, disclosure_payload, load_protocol, verify_measured_facts,
    )

    try:
        doc = load_protocol()
        payload = disclosure_payload()
    except EventSemanticsError as exc:
        console.print(f"[red]披露协议 fail-closed: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    drift = verify_measured_facts(data_root=DATA_ROOT) if verify else None

    if json_out:
        console.print_json(_json.dumps(
            {"disclosure": payload, "protocol": doc, "measured_facts_check": drift},
            ensure_ascii=False,
        ))
        return

    console.print(f"[bold]{payload['disclosure_protocol_id']}[/bold] "
                  f"v{payload['disclosure_protocol_version']} "
                  f"sha={payload['disclosure_protocol_sha256'][:12]}")
    console.print(f"决策: 方案 {payload['decision']}（{payload['decision_date']}，用户选定）")
    console.print(f"改变历史数字: {payload['changes_any_historical_number']}   "
                  f"授予晋级资格: {payload['eligible_for_promotion']}")

    console.print("\n[bold]已披露的口径差[/bold]")
    for d in doc["disclosed_differentials"]:
        console.print(f"  · [cyan]{d['id']}[/cyan] ({d['severity']})")
        for field in ("backtest_assumption", "backtest", "detail"):
            if d.get(field):
                console.print(f"      回测: {d[field]}")
                break
        for field in ("production_reality", "production"):
            if d.get(field):
                console.print(f"      生产: {d[field]}")
                break
        if d.get("consequence"):
            console.print(f"      后果: {d['consequence']}")

    console.print("\n[bold]正式判定前必须关闭的未核实项[/bold]")
    for q in doc["open_questions_must_close_before_formal_use"]:
        console.print(f"  · [yellow]{q['id']}[/yellow] — {q['question']}")
        console.print(f"      关闭方式: {q['how_to_close']}")

    if drift:
        color = "green" if drift["status"] == "matches" else "yellow"
        console.print(f"\nmeasured_facts 复核: [{color}]{drift['status']}[/{color}]"
                      f"（记录于 {drift.get('measured_at')}）")
        if drift.get("drift"):
            console.print(f"  drift: {drift['drift']}")
            console.print(f"  {drift['note']}")


@app.command("screen-backtest")
def screen_backtest(
    months: int = typer.Option(12, help="回测月数"),
    rebalance: int = typer.Option(5, help="每N个交易日调仓"),
    top: int = typer.Option(10, help="每期持有N只"),
    cash: float = typer.Option(1_000_000.0, help="初始资金"),
    no_events: bool = typer.Option(False, help="跳过事件分(纯技术对比时用)"),
    strict_pit_replay: bool = typer.Option(
        False,
        "--strict-pit-replay",
        help="仅使用同日已闭合审计的 PIT/事件快照；绝不退回当前股票池",
    ),
    start_date: str = typer.Option(
        None, "--start-date",
        help="固定起始日期 YYYY-MM-DD（严格回放用，替代 --months 推算）",
    ),
    as_of: str = typer.Option(
        None, "--as-of",
        help="截断日期 YYYY-MM-DD：所有价格/指数只保留<=该日的bar，保证可重建性",
    ),
    workers: int = typer.Option(
        1, "--workers",
        help=(
            "并行打分进程数(1=串行, 0=自动取cpu-1)。逐股打分互不依赖, "
            "结果与串行逐位相同；strict/as-of 冻结路径固定串行"
        ),
    ),
):
    """选股器历史回测(qlib式验证): Rank IC + 分层收益 + TopN轮动净值 vs 沪深300。

    三配置消融对比: 综合(技术+事件) / 纯技术 / 纯事件, 验证选股到底有没有效。
    """
    from quantbox.core.fees import ASHARE_FEES
    from quantbox.research.registry import config_hash as _config_hash
    from quantbox.research.screen_backtest import (
        CONFIG_LABELS, CONFIGS, MIN_TECHNICAL_HISTORY_BARS, ScreenBacktest, save_report,
    )
    from quantbox.research import strict_runner as _strict_runner

    # A0: as_of 冻结窗口的起点必须显式固定。留空会退回 --months 推算, 窗口随
    # "今天"漂移, 证据包无法重建 —— 先失败, 不要跑完再发现。
    if as_of and not start_date:
        console.print(
            "[red]--as-of 必须与 --start-date 同时给出（协议冻结窗口起点，"
            "不允许用 --months 推算）。[/red]"
        )
        raise typer.Exit(code=2)

    bt = ScreenBacktest(
        months=months, rebalance_days=rebalance, top_n=top, cash=cash,
        with_events=not no_events, store=_data_store(),
        strict_pit_replay=strict_pit_replay,
        start_date=pd.Timestamp(start_date) if start_date else None,
        as_of=pd.Timestamp(as_of) if as_of else None,
        workers=workers,
    )
    result = bt.run()

    def _strict_parameters() -> dict:
        """协议校验所需的完整参数集；缺一项 build_evidence 就 fail-closed。"""
        parameters = {
            "primary_config": "smart_regime",
            "months": months,
            "rebalance_days": rebalance,
            "top_n": top,
            "cash": cash,
            "with_events": not no_events,
            "pit_aware": bt.pit_aware,
            "strict_pit_replay": bool(strict_pit_replay),
            "min_technical_history_bars": MIN_TECHNICAL_HISTORY_BARS,
            "max_stale_days": bt.max_stale_days,
            "fees": {
                "commission_rate": ASHARE_FEES.commission_rate,
                "min_commission": ASHARE_FEES.min_commission,
                "stamp_tax_sell": ASHARE_FEES.stamp_tax_sell,
                "slippage_bps": float(ASHARE_FEES.slippage_bps),
            },
            "start_date": start_date,
            "as_of": as_of,
        }
        parameters["config_hash"] = _config_hash(parameters)
        return parameters

    def _write_strict_evidence(audit: dict, *, metrics: dict | None = None) -> Path | None:
        """A0: as_of 模式下无论通过与否都写不可变证据包（编排在 strict_runner）。"""
        if not as_of:
            return None
        return _strict_runner.write_strict_evidence(
            audit=audit, parameters=_strict_parameters(), result=result,
            start_date=start_date or "", as_of=as_of, metrics=metrics,
            report_root=REPORT_ROOT,
        )

    def _write_strict_audit(audit: dict, *, valid: bool) -> Path:
        """通过与否都落审计 JSON：通过却不留制品会让当天结果只存在于终端。"""
        return _strict_runner.write_strict_audit(
            audit, _strict_parameters(), valid=valid, report_root=REPORT_ROOT,
        )

    if strict_pit_replay:
        audit = result.get("strict_replay_audit") or {}
        console.print(
            "[bold]严格 PIT 回放审计:[/bold] "
            f"dates={len(audit.get('signal_dates_used') or [])}, "
            f"valid_for_inference={bool(audit.get('valid_for_inference'))}, "
            f"blockers={audit.get('blockers') or []}"
        )
        console.print(
            "[dim]资格位(协议钉死): "
            "eligible_for_parameter_selection/validation/holdout/promotion=false[/dim]"
        )

        strict_valid = bool(audit.get("valid_for_inference"))
        audit_path = _write_strict_audit(audit, valid=strict_valid)
        console.print(f"审计报告: {audit_path}")

        primary_metrics = (
            ((result.get("sims") or {}).get("smart_regime") or {}).get("metrics")
            if strict_valid else None
        )
        try:
            ev_path = _write_strict_evidence(audit, metrics=primary_metrics)
        except RuntimeError as exc:
            # 证据包写不出来是硬失败；但未通过门槛的运行仍要保持既有退出码 2，
            # 不能让证据异常把"数据门槛未过"伪装成别的失败。
            console.print(f"[red]证据包 fail-closed: {exc}[/red]")
            if strict_valid:
                raise typer.Exit(code=3) from exc
            ev_path = None
        if ev_path is not None:
            console.print(f"证据包: {ev_path}")
        elif as_of is None:
            console.print(
                "[dim]未给 --as-of：只落审计 JSON，不生成不可变证据包"
                "（协议要求 as_of 才能绑定价格投影）。[/dim]"
            )

        if not strict_valid:
            console.print(
                "[red]严格 PIT 回放未通过数据门槛：不展示收益表，不写入普通回测报告，"
                "也不允许用于选参数或晋级。[/red]"
            )
            raise typer.Exit(code=2)

        console.print(
            "[yellow]严格回放通过数据门槛：仅诊断用途；已落审计"
            + ("+不可变证据包" if ev_path is not None else "")
            + "；不写入普通 screener 报告，不开放参数选择/晋级。[/yellow]"
        )

    # ---- IC表 ----
    ana = result["analytics"]
    table = Table(title=f"因子预测力 (Rank IC, {rebalance}日前瞻, {result['signal_days']}期)")
    for col in ["配置", "IC均值", "ICIR", "IC>0比例", "期数"]:
        table.add_column(col)
    for c in ("combined", "tech", "event"):
        st = ana["ic"].get(c, {})
        if not st.get("n"):
            table.add_row(CONFIG_LABELS[c], "-", "-", "-", "0")
            continue
        ic_mean = st["ic_mean"]
        style = "green" if ic_mean > 0.02 else "red" if ic_mean < 0 else "yellow"
        table.add_row(
            CONFIG_LABELS[c],
            f"[{style}]{ic_mean:+.4f}[/{style}]",
            f"{st['icir']:.2f}" if st.get("icir") is not None else "-",
            f"{st['ic_pos_rate']:.0%}",
            str(st["n"]),
        )
    console.print(table)

    # ---- 分层表 ----
    q = ana.get("quintile_fwd_ret") or {}
    if q:
        table = Table(title="分层回测 (综合分五档, 每期平均前瞻收益; 单调递增=有区分度)")
        for col in ["Q1(最低)", "Q2", "Q3", "Q4", "Q5(最高)", "Q5-Q1"]:
            table.add_column(col)
        spread = q["Q5"] - q["Q1"]
        table.add_row(
            *[f"{q[f'Q{k}']:+.2%}" for k in range(1, 6)],
            f"[{'green' if spread > 0 else 'red'}]{spread:+.2%}[/{'green' if spread > 0 else 'red'}]",
        )
        console.print(table)

    # ---- 组合对比表 ----
    bench = result["benchmark_return"]
    table = Table(title=f"Top{top}轮动组合 ({result['window'][0]} ~ {result['window'][1]}, 含佣金/印花税/滑点/涨跌停限制)")
    for col in ["配置", "总收益", "超额(vs沪深300)", "年化", "最大回撤", "夏普", "交易数", "胜率"]:
        table.add_column(col)
    for c in CONFIGS:
        m = result["sims"][c]["metrics"]
        exc = m["total_return"] - bench
        style = "green" if exc > 0 else "red"
        table.add_row(
            CONFIG_LABELS[c],
            f"{m['total_return']:+.1%}",
            f"[{style}]{exc:+.1%}[/{style}]",
            f"{m['cagr']:+.1%}",
            f"{m['max_drawdown']:.1%}",
            f"{m['sharpe']:.2f}",
            str(m["num_trades"]),
            f"{m['win_rate']:.0%}",
        )
    console.print(table)
    console.print(f"[dim]基准: 沪深300同期 {bench:+.1%} | 股票池{result['universe_size']}只(本地缓存, 有幸存者偏差) | 信号日收盘打分, 次日开盘成交[/dim]")

    # A0: as_of / strict 结果不得进入普通 screener 报告通道。
    if as_of or strict_pit_replay:
        console.print(
            "[dim]已跳过普通 save_report（严格/as_of 回放只允许证据包或审计制品）。[/dim]"
        )
        return

    tag = save_report(result, REPORT_ROOT)
    console.print(f"报告已保存: reports/{tag}_* (聪明钱配置净值已入面板'回测报告'页, 四配置完整对比在 {tag}_full.json)")


app.add_typer(data_archive_app, name="data-archive")


app.add_typer(hypothesis_app, name="hypothesis")


@app.command("retirement-status")
def retirement_status(
    as_json: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
):
    """按冻结的退役条件(strategy_retirement_v1)只读评估各主线是否该退役。

    只报告，不执行：退役由用户决定。缺制品固定报 insufficient_data。
    """
    from quantbox.research.retirement import evaluate_all

    outcome = evaluate_all(REPORT_ROOT)
    if as_json:
        console.print_json(json.dumps(outcome, ensure_ascii=False))
        return

    console.print(
        f"[bold]退役评估 ({outcome['protocol_id']})[/bold] "
        f"automatic_action=false, 需用户授权"
    )
    table = Table(title="冻结退役条件评估(只读)")
    for col in ["主线", "状态", "理由"]:
        table.add_column(col)
    for row in outcome["targets"]:
        style = {
            "retire_recommended": "red",
            "retire_or_fix_pipeline": "yellow",
            "retire_candidate_review": "yellow",
        }.get(row["status"], "dim")
        table.add_row(
            row["target"], f"[{style}]{row['status']}[/{style}]",
            str(row.get("reason") or "-"),
        )
    console.print(table)
    if outcome["action_required"]:
        console.print(
            "[yellow]有主线触发退役条件：需要你显式决定退役或修管道，"
            "不允许默认继续采集。[/yellow]"
        )


@app.command("run-protocol")
def run_protocol(
    window: str = typer.Argument(..., help="预注册窗口 ID: A2(最低窗口) / A3(扩展窗口)"),
    as_of: str = typer.Option(
        None, "--as-of",
        help="仅 A3 需要（只允许向前扩展）；A2 的 as_of 由协议钉死，不接受覆盖",
    ),
):
    """按冻结协议跑严格 PIT 回放：参数全部来自协议 JSON，不接受手输数字。

    这是 A2/A3 的唯一推荐入口。`screen-backtest` 的裸选项仍然存在，但那条路径要
    自己保证参数与协议一致；这里参数漂移不可能发生。
    """
    from quantbox.research.strict_runner import StrictRunError, run_protocol_window

    try:
        outcome = run_protocol_window(
            window, as_of=as_of, data_root=DATA_ROOT, report_root=REPORT_ROOT,
        )
    except StrictRunError as exc:
        console.print(f"[red]协议执行 fail-closed: {exc}[/red]")
        raise typer.Exit(code=2) from exc
    except RuntimeError as exc:
        # 前置条件失败（本地日线未覆盖 as_of、窗口过短、快照缺失等）：诚实阻断，
        # 不要吐 traceback 把"数据没准备好"伪装成程序崩溃。
        console.print(f"[red]前置条件 fail-closed: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    win = outcome["window"]
    console.print(
        f"[bold]协议窗口 {win['window_id']}[/bold] "
        f"start={win['start_date']} as_of={win['as_of']} "
        f"verdict_type={win['verdict_type']}"
    )
    console.print(
        f"信号日 {len(outcome['signal_dates'])} 个，"
        f"valid_for_inference={outcome['valid_for_inference']}，"
        f"blockers={outcome['blockers']}"
    )
    console.print(f"审计报告: {outcome['audit_path']}")
    console.print(
        "[dim]资格位(协议钉死): "
        "eligible_for_parameter_selection/validation/holdout/promotion=false[/dim]"
    )
    if outcome["evidence_path"] is not None:
        console.print(f"证据包: {outcome['evidence_path']}")
    if outcome["evidence_error"]:
        console.print(f"[red]证据包 fail-closed: {outcome['evidence_error']}[/red]")

    if not outcome["valid_for_inference"]:
        console.print(
            "[red]未通过数据门槛：不展示收益指标，不允许用于选参数或晋级。[/red]"
        )
        raise typer.Exit(code=2)
    if outcome["evidence_error"]:
        raise typer.Exit(code=3)
    console.print(
        "[yellow]通过数据门槛：仅诊断用途。指标只存在于审计+证据包，"
        "不进入普通 screener 报告通道。[/yellow]"
    )


@app.command("adjudicate")
def adjudicate(
    window: str = typer.Argument(..., help="预注册窗口 ID: A2 / A3"),
    as_of: str = typer.Option(
        None, "--as-of", help="仅 A3 需要（只允许向前扩展）",
    ),
):
    """按冻结协议执行正式门判定（六个门 + 完整月定义），结果三选一。

    全过 -> needs_validation（只是可以进入 validation，不是晋级也不是交易许可）；
    样本充足而任一门失败 -> reject_frozen_v1；数据不足 -> blocked_continue_collecting。
    """
    from quantbox.research.strict_adjudicator import (
        AdjudicationError,
        adjudicate_protocol_window,
    )
    from quantbox.research.strict_runner import StrictRunError

    try:
        outcome = adjudicate_protocol_window(
            window, as_of=as_of, data_root=DATA_ROOT, report_root=REPORT_ROOT,
        )
    except (StrictRunError, AdjudicationError) as exc:
        console.print(f"[red]判定 fail-closed: {exc}[/red]")
        raise typer.Exit(code=2) from exc
    except RuntimeError as exc:
        console.print(f"[red]前置条件 fail-closed: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    body = outcome["adjudication"]
    months = body["complete_months"]
    console.print(
        f"[bold]正式门判定 {body['window']['window_id']}[/bold] "
        f"start={body['window']['start_date']} as_of={body['window']['as_of']}"
    )
    console.print(
        f"完整月: {months['complete_months'] or '无'} "
        f"(需要 >= {months['minimum_required']})"
    )
    table = Table(title="协议正式门(阈值来自已冻结 harness)")
    for col in ["门", "观测值", "阈值", "结果"]:
        table.add_column(col)
    for gate in body["formal_gates"]["gates"]:
        state = "[green]通过[/green]" if gate["passed"] else (
            "[yellow]不可评估[/yellow]" if not gate["evaluable"] else "[red]失败[/red]"
        )
        table.add_row(gate["id"], str(gate["observed"]), str(gate["threshold"]), state)
    console.print(table)

    verdict = body["verdict"]
    style = {
        "needs_validation": "green",
        "reject_frozen_v1": "red",
        "blocked_continue_collecting": "yellow",
    }.get(verdict, "white")
    console.print(f"[{style}]verdict={verdict}[/{style}]  {body['verdict_reason']}")
    console.print(f"判定制品: {outcome['path']}")
    console.print(
        "[dim]needs_validation 只表示可以进入 validation；holdout 与实盘仍需"
        "另行授权，eligible_for_promotion 永远为 false。[/dim]"
    )
    if verdict == "blocked_continue_collecting":
        raise typer.Exit(code=2)


@app.command("strict-evidence-verify")
def strict_evidence_verify(
    path: str = typer.Argument(
        None,
        help="evidence.json 路径；留空则校验 reports/automation/strict_pit_evidence 下全部",
    ),
):
    """校验严格回放证据包完整性（篡改/协议漂移/run_id 不符一律报错）。"""
    from quantbox.research.strict_evidence import verify_evidence

    if path:
        targets = [Path(path)]
    else:
        root = REPORT_ROOT / "automation" / "strict_pit_evidence"
        targets = sorted(root.rglob("evidence.json"))
    if not targets:
        console.print("[yellow]没有找到证据包[/yellow]")
        raise typer.Exit(code=1)

    failed = 0
    for target in targets:
        result = verify_evidence(target)
        if result["valid"]:
            console.print(f"[green]OK[/green] {target}")
        else:
            failed += 1
            console.print(f"[red]INVALID[/red] {target}")
            for err in result["errors"]:
                console.print(f"  - {err}")
    console.print(f"[bold]校验 {len(targets)} 份，失败 {failed} 份[/bold]")
    if failed:
        raise typer.Exit(code=2)


@app.command("track-record")
def track_record_cmd():
    """榜单追踪(系统自我审计): 验证历史推荐的真实超额收益 vs 沪深300。"""
    from quantbox.research.track_record import run

    result = run(verbose=True)
    n = result.get("n_periods", 0)
    if n == 0:
        console.print("[yellow]无历史 screen_*.json 报告可追踪[/yellow]")
        return
    if "error" in result:
        console.print(f"[red]追踪失败: {result['error']} (指数数据不可用)[/red]")
        return

    rolling = result.get("rolling", {})
    console.print(f"[bold]榜单追踪: {n} 期报告[/bold]")
    table = Table(title="各榜滚动超额统计 (T+5/T+20, 等权减沪深300)")
    for col in ["榜单", "期数(T+5)", "T+5胜率", "T+5平均超额", "期数(T+20)", "T+20胜率", "T+20平均超额"]:
        table.add_column(col)
    for tkey, s in rolling.items():
        if not any(s.get(f"n_periods_{n}") for n in (5, 20)):
            continue
        table.add_row(
            tkey,
            str(s.get("n_periods_5", 0)),
            f"{s['win_rate_5']:.0%}" if s.get("win_rate_5") is not None else "-",
            f"{s['avg_exc_5']:+.2%}" if s.get("avg_exc_5") is not None else "-",
            str(s.get("n_periods_20", 0)),
            f"{s['win_rate_20']:.0%}" if s.get("win_rate_20") is not None else "-",
            f"{s['avg_exc_20']:+.2%}" if s.get("avg_exc_20") is not None else "-",
        )
    console.print(table)
    console.print(
        "[dim]期数少(<5)时结论仅供参考; T+20 未到期的字段为 null; "
        "结果存 reports/track_record.json[/dim]"
    )


@app.command("data-contract-check")
def data_contract_check_cmd(
    trigger: str = typer.Option(
        "manual_cli",
        "--trigger",
        help="审计触发来源: manual_cli/dashboard/systemd_weekly",
    ),
):
    """独立数据契约体检；任何 skip 都按降级而不是成功处理。"""
    from quantbox.production.data_contract_check import (
        DataContractCheckAlreadyRunning,
        DataContractCheckError,
        result_as_json,
        run_data_contract_check,
    )

    try:
        result = run_data_contract_check(trigger=trigger)
    except DataContractCheckAlreadyRunning as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(code=3) from exc
    except DataContractCheckError as exc:
        console.print(f"[red]数据契约体检无法生成可信证据: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    typer.echo(result_as_json(result))
    if result["runner_exit_code"]:
        raise typer.Exit(code=int(result["runner_exit_code"]))


@app.command("track-outcomes")
def track_outcomes_cmd(
    as_of: str = typer.Option(None, "--as-of", help="评估截止日 YYYY-MM-DD(默认今天)"),
    force: bool = typer.Option(False, "--force", help="强制重算已存在 outcome"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只报会算哪些, 不落盘"),
    config_path: str = typer.Option(
        "quantbox/production/configs/ashare_observer_v1.json",
        "--config", help="frozen config 路径(派生 cost_model)",
    ),
):
    """S3: 不可变 T+5/T+20 前向追踪 outcome artifact 流水线。

    对每个 reports/screen_*.json 算一份不可变 outcome(含全部 track × T+5/T+20),
    新制品落盘到 reports/automation/outcomes/<report_sha[:12]>/<as_of>/outcome.json;
    schema 迁移写入 outcome.vN.json 并保留旧文件;
    同 (report_sha, as_of) 已存在则 already_present 不重算(幂等)。
    完成后从 artifacts 重建聚合 track_record.json(原子写, 可复算)。

    不消费 holdout、不调参、不训练、不下单。真实数据验收待 S2 解阻塞后。
    """
    from zoneinfo import ZoneInfo
    from quantbox.production.ashare_tracking import run_ashare_tracking

    eval_as_of = as_of or datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    if dry_run:
        import hashlib
        import json as _json
        from pathlib import Path as _Path

        from quantbox.paths import REPORTS_DIR
        from quantbox.research.track_record import current_outcome_artifact_path

        files = sorted(_Path(REPORTS_DIR).glob("screen_*.json"))
        console.print(f"[bold]track-outcomes: {len(files)} 期报告, as_of={eval_as_of}[/bold]")
        for f in files:
            rep = _json.loads(f.read_text(encoding="utf-8"))
            sha = hashlib.sha256(
                _json.dumps(rep, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()
            p = current_outcome_artifact_path(REPORTS_DIR, sha, eval_as_of)
            exists = "已存在" if p is not None else "将新建或迁移"
            console.print(f"  {f.name} -> report_sha={sha[:12]}... {exists}")
        console.print("[dim]dry-run: 未落盘[/dim]")
        return
    status = run_ashare_tracking(
        evaluation_as_of=eval_as_of,
        config_path=config_path,
        force=force,
    )
    typer.echo(json.dumps(status, ensure_ascii=False, indent=2))
    if status.get("status") in {"failed", "partial_failure"}:
        raise typer.Exit(code=2)


@app.command("refresh-industry")
def refresh_industry():
    """强制刷新申万一级行业映射(拉取东财板块成分, 存 data/industry_map.parquet)。"""
    from quantbox.data.industry import refresh

    df = refresh()
    if df.empty:
        console.print("[red]行业映射刷新失败(东财板块接口可能被代理拦截)[/red]")
        return
    from collections import Counter
    counts = Counter(df["industry"])
    console.print(f"[green]行业映射刷新完成: {len(df)} 只股票, {len(counts)} 个行业[/green]")
    table = Table(title="行业分布 Top 10")
    table.add_column("行业", overflow="fold")
    table.add_column("股票数", justify="right")
    for ind, n in counts.most_common(10):
        table.add_row(ind, str(n))
    console.print(table)


@app.command("ml-train")
def ml_train(
    months: int = typer.Option(12, help="训练样本月数(受事件历史限制)"),
    rebalance: int = typer.Option(5, help="信号采样间隔(交易日)"),
    top: int = typer.Option(10, help="OOS组合每期持有N只"),
    compare: bool = typer.Option(False, "--compare", help="B9: 跑 regression vs lambdarank 对比, OOS IC 高者存盘(耗时约2x)"),
):
    """训练ML截面排序器(LightGBM): walk-forward评估 + 保存模型供screen使用。

    19个因子(动量/位置/量能/波动/RS/事件 + B5基本面 roe/np_yoy/rev_yoy)预测未来5日收益的截面分位。
    --compare: B9 对比 regression(默认) 与 lambdarank(学排名) 两种目标函数, OOS RankIC 高者存为正式模型。
    """
    from quantbox.research.ml_ranker import MODEL_PATH, MLRanker

    ranker = MLRanker(months=months, rebalance_days=rebalance, top_n=top, store=_data_store())

    if compare:
        # B9: 对比训练, 赢家存盘
        cmp = ranker.train_compare()
        ct = Table(title="B9 对比训练: regression vs lambdarank")
        ct.add_column("目标函数")
        ct.add_column("OOS RankIC", justify="right")
        ct.add_column("ICIR", justify="right")
        ct.add_column("OOS组合收益", justify="right")
        ct.add_column("OOS夏普", justify="right")
        for obj in ("regression", "lambdarank"):
            d = cmp[obj]
            mark = " ★赢家" if cmp["winner"] == obj else ""
            ct.add_row(
                obj + mark,
                f"{d['ic_mean']:+.4f}" if d.get("ic_mean") is not None else "-",
                f"{d['icir']:.2f}" if d.get("icir") is not None else "-",
                f"{d['oos_return']:+.1%}" if d.get("oos_return") is not None else "-",
                f"{d['oos_sharpe']:.2f}" if d.get("oos_sharpe") is not None else "-",
            )
        console.print(ct)
        console.print(f"[green]赢家模型已保存: {MODEL_PATH} (objective={cmp['winner']})[/green]")
        console.print(f"对比报告: reports/ml_compare_*.json")
        return

    report = ranker.train_eval()

    ic = report["ic"]
    table = Table(title=f"ML排序器 walk-forward评估 (OOS: {report['oos_window'][0]} ~ {report['oos_window'][1]})")
    table.add_column("指标")
    table.add_column("数值", justify="right")
    m = report["oos_topk"]
    for name, value in [
        ("样本数", f"{report['samples']:,}"),
        ("OOS信号日", str(report["oos_days"])),
        ("滚动重训次数", str(report["retrains"])),
        ("OOS Rank IC", f"{ic['ic_mean']:+.4f}" if ic.get("ic_mean") is not None else "-"),
        ("ICIR", f"{ic['icir']:.2f}" if ic.get("icir") is not None else "-"),
        ("IC>0比例", f"{ic['ic_pos_rate']:.0%}" if ic.get("ic_pos_rate") is not None else "-"),
        (f"OOS Top{top}组合收益", f"{m['total_return']:+.1%}"),
        ("同期沪深300", f"{report['oos_benchmark_return']:+.1%}"),
        ("OOS最大回撤", f"{m['max_drawdown']:.1%}"),
        ("OOS夏普", f"{m['sharpe']:.2f}"),
        ("OOS胜率", f"{m['win_rate']:.0%}"),
    ]:
        table.add_row(name, value)
    console.print(table)

    imp = report["feature_importance"]
    table = Table(title="特征重要性 (gain占比)")
    table.add_column("特征")
    table.add_column("占比", justify="right")
    for k, v in list(imp.items())[:12]:
        table.add_row(k, f"{v:.1%}")
    console.print(table)
    console.print(f"[green]模型已保存: {MODEL_PATH} — screen命令将自动输出ML排序榜[/green]")


@app.command("event-study")
def event_study(
    months: int = typer.Option(12, help="回看月数"),
    max_per_signal: int = typer.Option(300, help="每个信号最多采样事件数"),
    fetch_budget: int = typer.Option(400, help="最多新下载多少只股票的日线"),
    minutes: float = typer.Option(25.0, help="总时间预算(分钟)"),
    no_apply: bool = typer.Option(False, help="只看结果, 不写入event_weights.json"),
    as_of: str = typer.Option(
        None,
        help="研究锚点 YYYY-MM-DD；做 qeval 校准时必须设为 train 截止日，避免偷看 validation/holdout",
    ),
    refresh_cached: bool = typer.Option(
        True,
        "--refresh-cached/--no-refresh-cached",
        help="是否刷新超过7天的已有价格缓存；绑定指纹的研究应使用 --no-refresh-cached",
    ),
):
    """事件研究: 用历史行情实测各事件信号的10日超额收益, 自动校准选股权重。

    这是把事件权重从"拍脑袋"变成"有据可依"的关键一步; 结果写入
    reports/event_weights.json 后, screen命令自动使用校准权重。
    """
    from quantbox.research.event_study import EventStudy

    study = EventStudy(
        months=months, max_per_signal=max_per_signal,
        fetch_budget=fetch_budget, time_budget_min=minutes,
        store=_data_store(),
        as_of=as_of,
        refresh_cached=refresh_cached,
    )
    summary, weights = study.run(report_dir=REPORT_ROOT, apply=not no_apply)

    from quantbox.data.events import DEFAULT_WEIGHTS

    def _p(r, col, fmt=":+.2%"):
        v = r.get(col)
        return ("{" + fmt + "}").format(v) if v is not None and pd.notna(v) else "-"

    anchor_note = f", as-of {study._anchor():%Y-%m-%d}" if as_of else ""
    table = Table(title=f"事件信号有效性 (近{months}月, 10日窗口{anchor_note})")
    for col in ["信号", "样本", "原始超额", "动量调整后", "胜率", "t值", "默认权重", "校准权重"]:
        table.add_column(col, overflow="fold")
    for key, r in summary.iterrows():
        w_new = weights.get(key)
        style = "green" if (w_new or 0) > 0 else "red" if (w_new or 0) < 0 else "dim"
        table.add_row(
            str(key),
            f"{int(r['n'])}",
            _p(r, "exc10_mean"),
            _p(r, "adj10_mean"),
            _p(r, "adj10_win", ":.0%") if pd.notna(r.get("adj10_win")) else _p(r, "exc10_win", ":.0%"),
            _p(r, "adj10_t", ":.1f") if pd.notna(r.get("adj10_t")) else _p(r, "exc10_t", ":.1f"),
            f"{DEFAULT_WEIGHTS.get(key, 0):+g}",
            f"[{style}]{w_new:+g}[/{style}]" if w_new is not None else "[dim]样本不足[/dim]",
        )
    console.print(table)
    console.print(
        "[dim]动量调整后=事件超额-同动量桶随机对照均值(剔除'事件股本来就是动量股'的混淆); "
        "方向与先验矛盾的信号归零; 解禁类为解禁日前10交易日[/dim]"
    )


@app.command()
def events(
    top: int = typer.Option(10, help="每类事件显示前N条"),
    save: bool = typer.Option(False, help="保存事件雷达JSON到reports/"),
):
    """A股事件雷达: 增持/回购/业绩预告/机构调研/大宗溢价/解禁/龙虎榜机构/涨停池。

    这些是领先信号(公开但少有人系统性盯), 区别于滞后的新闻热度。
    """
    from quantbox.data.events import EventSnapshot

    console.print("[bold]拉取事件快照(约1-2分钟, 视代理网络)...[/bold]")
    snap = EventSnapshot.collect(verbose=True)
    radar = snap.radar(top=top)

    for sec in radar["sections"]:
        rows = sec.get("rows") or []
        if not rows:
            continue
        table = Table(title=sec["title"])
        columns = sec["columns"]
        for col in columns:
            table.add_column(col["label"], overflow="fold")
        for r in rows:
            table.add_row(*[str(r.get(c["key"], "") if r.get(c["key"]) is not None else "") for c in columns])
        console.print(table)

    if radar["failures"]:
        console.print(f"[yellow]失败的事件源(代理拦截): {', '.join(radar['failures'])}[/yellow]")
    if save:
        REPORT_ROOT.mkdir(exist_ok=True)
        out = REPORT_ROOT / f"events_{datetime.now():%Y%m%d}.json"
        out.write_text(json.dumps(radar, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"已保存: {out}")


@app.command()
def paper(
    symbols: str = typer.Option(..., help="逗号分隔或'top8'/'majors'"),
    strategy: str = typer.Option("dual_ma"),
    timeframe: str = typer.Option("1h"),
    cash: float = typer.Option(10_000.0, help="模拟盘初始资金(首次运行时生效)"),
    params: str = typer.Option(None, help="策略参数JSON"),
    leverage: float = typer.Option(1.0, help=">1启用期货模拟盘: 双向持仓/保证金/资金费/强平"),
    once: bool = typer.Option(False, help="只跑一轮(配合系统定时任务)"),
):
    """加密货币模拟盘。现货模式存paper_account.json, 期货模式存paper_futures_account.json"""
    from quantbox.live.broker import FuturesPaperBroker, PaperBroker
    from quantbox.live.guards import default_guards
    from quantbox.live.runner import LiveRunner

    symbol_list = _parse_symbols(symbols)
    if leverage > 1:
        broker = FuturesPaperBroker(initial_cash=cash, leverage=leverage)
        # guard是防bug兜底而非风控: 上限设为策略自身名义上限(0.3*杠杆)的1.2倍,
        # 保证正常信号永不被拦, 只拦截仓位计算异常
        guards = default_guards(symbol_list, max_position_pct=0.36 * leverage)
        mode = f"期货 {leverage:g}x"
    else:
        broker = PaperBroker(initial_cash=cash)
        guards = default_guards(symbol_list)
        mode = "现货"
    strat = STRATEGIES[strategy](_parse_params(params))
    runner = LiveRunner(
        symbol_list, strat, broker, timeframe=timeframe,
        guards=guards, leverage=leverage,
    )
    console.print(f"[bold]模拟盘({mode}): {symbols} @ {timeframe} | 现金 {broker.cash():,.2f}[/bold]")
    if once:
        runner.run_once()
        console.print(f"本轮完成。现金: {broker.cash():,.2f}")
    else:
        runner.run_forever()


# perp-demo 顶层命令已拆到 quantbox/cli_perp_demo.py。
# 这一行必须留在此处(paper 之后 / live 之前): Typer 保留声明顺序,
# 移动它会改变 --help 的命令排列。
_register_perp_demo(app)

@app.command()
def live(
    symbols: str = typer.Option(...),
    strategy: str = typer.Option("dual_ma"),
    timeframe: str = typer.Option("1h"),
    exchange: str = typer.Option("okx"),
    config: str = typer.Option(None, help="包含api_key/secret的配置文件(默认仓库根 live_config.json)"),
    params: str = typer.Option(None),
    yes: bool = typer.Option(False, "--yes", help="确认使用真实资金"),
):
    """加密货币实盘交易(真实资金, 需API key)"""
    from quantbox.live.broker import CcxtBroker
    from quantbox.live.runner import LiveRunner
    from quantbox.paths import ROOT

    if not yes:
        console.print("[red]实盘会动用真实资金! 确认请加 --yes 参数[/red]")
        raise typer.Exit(code=1)

    cfg_path = Path(config) if config else ROOT / "live_config.json"
    if not cfg_path.exists():
        console.print(f'[red]缺少配置文件 {cfg_path}, 格式: {{"api_key": "...", "secret": "..."}}[/red]')
        raise typer.Exit(code=1)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    from quantbox.live.guards import default_guards

    symbol_list = _parse_symbols(symbols)
    broker = CcxtBroker(exchange, cfg["api_key"], cfg["secret"])
    strat = STRATEGIES[strategy](_parse_params(params))
    runner = LiveRunner(
        symbol_list, strat, broker, timeframe=timeframe, exchange_id=exchange,
        guards=default_guards(symbol_list, max_position_pct=0.35),
    )
    console.print(f"[bold red]实盘启动: {symbols} @ {exchange} {timeframe}[/bold red]")
    runner.run_forever()


@app.command()
def optimize(
    market: str = typer.Option("crypto", help="crypto 或 ashare"),
    symbols: str = typer.Option("top8", help="'majors'/'top8' 或逗号分隔列表"),
    strategies: str = typer.Option(None, help="逗号分隔策略名, 默认按市场选"),
    timeframe: str = typer.Option("4h"),
    leverage_grid: str = typer.Option(None, help="逗号分隔杠杆列表, crypto默认'5,10,20', ashare固定1"),
    cash: float = typer.Option(10_000.0),
    start: str = typer.Option(None, help="回测开始日期 YYYY-MM-DD"),
    max_combos: int = typer.Option(60, help="最大组合数(超出则随机采样)"),
    workers: int = typer.Option(4, help="并行进程数(纯CPU)"),
    top: int = typer.Option(15, help="显示前N名"),
):
    """参数扫描优化: 网格搜索×杠杆, 按总收益率排序, 附样本内外验证"""
    from quantbox.optimize import run_sweep

    mkt = Market(market)
    store = _data_store()
    symbol_list = _parse_symbols(symbols, market)

    if strategies:
        strat_list = [s.strip() for s in strategies.split(",") if s.strip()]
    else:
        strat_list = (
            ["donchian", "supertrend", "momentum_rotation"]
            if mkt == Market.CRYPTO
            else ["trend_follow", "rsi_reversion", "dual_ma"]
        )
    unknown = [s for s in strat_list if s not in STRATEGIES]
    if unknown:
        console.print(f"[red]未知策略: {unknown}, 可选: {list(STRATEGIES)}[/red]")
        raise typer.Exit(code=1)

    if leverage_grid:
        lev_list = [float(x) for x in leverage_grid.split(",")]
    else:
        lev_list = [5.0, 10.0, 20.0] if mkt == Market.CRYPTO else [1.0]
    if mkt != Market.CRYPTO:
        lev_list = [1.0]

    data = {}
    for sym in symbol_list:
        df = store.load(mkt, sym, timeframe)
        if df is None or df.empty:
            console.print(f"{sym}: 本地无缓存, 自动下载...")
            try:
                df = store.update(mkt, sym, timeframe)
            except Exception as exc:
                console.print(f"[yellow]{sym}: 下载失败({exc}), 跳过[/yellow]")
                continue
        if df is None or df.empty:
            continue
        if start:
            df = df.loc[start:]
        data[sym] = df
    if not data:
        console.print("[red]无可用数据[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"[bold]优化 {strat_list} × 杠杆{lev_list} | {len(data)}个标的 @ {timeframe} "
        f"| 初始资金{cash:,.0f}[/bold]"
    )
    df = run_sweep(
        data, mkt, strat_list, lev_list,
        cash=cash, max_combos=max_combos, workers=workers, report_dir=REPORT_ROOT,
    )

    def _render(rows: "pd.DataFrame", title: str) -> None:
        table = Table(title=title)
        for col in ["#", "策略", "杠杆", "总收益", "样本内", "样本外", "三段", "回撤", "夏普", "交易", "强平", "参数"]:
            table.add_column(col, overflow="fold")
        for i, r in rows.iterrows():
            oos_style = "green" if r["ret_oos"] > 0 else "red"
            segs = f"{r['seg1']:+.0%}/{r['seg2']:+.0%}/{r['seg3']:+.0%}"
            table.add_row(
                str(i + 1),
                r["strategy"],
                f"{r['leverage']:g}x",
                f"{r['total_return']:+.1%}",
                f"{r['ret_is']:+.1%}",
                f"[{oos_style}]{r['ret_oos']:+.1%}[/{oos_style}]",
                segs,
                f"{r['max_drawdown']:.0%}",
                f"{r['sharpe']:.2f}",
                f"{r['num_trades']:.0f}",
                f"{r['liquidations']:.0f}",
                r["params"],
            )
        console.print(table)

    _render(df.head(top), f"Top {min(top, len(df))} (按总收益率排序)")

    from quantbox.optimize import robust_picks

    robust = robust_picks(df, top=10)
    if robust.empty:
        console.print("[yellow]稳健推荐为空: 没有组合同时满足 无强平+样本内为正+三段不深亏[/yellow]")
    else:
        _render(robust, "稳健推荐 (样本内前50%里按样本外重排, 无强平+三段不深亏)")
    console.print("[dim]样本外=后30%时段; 三段=时间均分三期各自收益; 稳健表才是防过拟合的选择依据[/dim]")


@app.command()
def news(
    symbol: str = typer.Option(None, help="6位股票代码; 不填则显示市场7x24快讯"),
    limit: int = typer.Option(20),
    lhb: bool = typer.Option(False, help="显示近一周龙虎榜"),
):
    """A股消息流: 个股新闻 / 市场快讯 / 龙虎榜"""
    from quantbox.data import news as news_mod

    if lhb:
        df = news_mod.lhb_today(limit=limit)
        if df.empty:
            console.print("[yellow]龙虎榜数据不可用(接口失败或非交易日)[/yellow]")
            return
        table = Table(title="近一周龙虎榜")
        for col in df.columns:
            table.add_column(str(col), overflow="fold")
        for _, r in df.iterrows():
            table.add_row(*[str(v) for v in r.values])
        console.print(table)
        return

    if symbol:
        df = news_mod.stock_news(symbol, limit=limit)
        title = f"{symbol} 个股新闻"
    else:
        df = news_mod.market_telegraph(limit=limit)
        title = "市场7x24快讯"
    if df.empty:
        console.print("[yellow]暂无数据(新闻接口可能被代理拦截)[/yellow]")
        return
    table = Table(title=title)
    table.add_column("时间")
    table.add_column("标题/内容", overflow="fold")
    table.add_column("来源")
    for _, r in df.iterrows():
        text = str(r.get("title") or "")[:80] or str(r.get("content") or "")[:80]
        table.add_row(f"{r['dt']:%m-%d %H:%M}", text, str(r.get("source", "")))
    console.print(table)


@app.command()
def dashboard(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8321),
):
    """启动Web图形面板(账户/K线/订单/信号/选股/回测)"""
    import os

    import uvicorn

    from quantbox.web.app import DASHBOARD_TOKEN_ENV

    # 面板含 POST 触发类端点且无用户体系；非 loopback 绑定必须显式配 token，
    # 否则拒绝启动（推荐仍用 SSH 隧道，而不是把它挂到网络上）。
    if host not in ("127.0.0.1", "::1", "localhost") and not os.environ.get(DASHBOARD_TOKEN_ENV):
        console.print(
            f"[red]拒绝在 {host} 上启动: 非 loopback 绑定需要设置 {DASHBOARD_TOKEN_ENV}。"
            "面板没有用户体系，建议改用 SSH 隧道访问 127.0.0.1。[/red]"
        )
        raise typer.Exit(code=2)

    console.print(f"[bold]面板启动: http://{host}:{port}[/bold]  (Ctrl+C 停止)")
    uvicorn.run("quantbox.web.app:app", host=host, port=port, log_level="warning")


# ============================================================
# data-sync —— 公开数据不可变清单与本地原子导入（无网络/无账户）

app.add_typer(data_sync_app, name="data-sync")


# ============================================================
# trading-calendar —— 完整月判定的基准尺（refresh 联网；verify/show 只读）

app.add_typer(trading_calendar_app, name="trading-calendar")


# ============================================================
# corpus-ledger —— append-only 权威语料台账（离线；只增不改）

app.add_typer(corpus_ledger_app, name="corpus-ledger")


# ============================================================
# perp-data —— 永续公共研究数据地基（只读交易所，不访问账户）

app.add_typer(perp_data_app, name="perp-data")


# qeval —— 无视觉、机器可判定的评估闭环(见 AI_SELF_IMPROVE.md 第 2 节)
# 所有命令 stdout 打 JSON/表格 + 正确退出码(通过=0, 拒绝/失败=非0)
# ============================================================
app.add_typer(qeval_app, name="qeval")


# v2-miner / v2-batch / v2-validation / v2-paper / etf-paper（实现在各自 cli_*.py）
app.add_typer(v2_miner_app, name="v2-miner")
app.add_typer(v2_batch_app, name="v2-batch")
app.add_typer(v2_validation_app, name="v2-validation")
app.add_typer(v2_paper_app, name="v2-paper")
app.add_typer(etf_paper_app, name="etf-paper")


if __name__ == "__main__":
    app()
