"""perp-data 永续合约数据与执行轨子命令。

从 quantbox/cli.py 拆出：主 CLI 曾达 3400+ 行 / 66 个命令。这里**只搬迁**，不改任何
命令名、选项名和行为（`tests/test_cli_surface.py` 对整个命令面做快照）。

沿用 `cli_crypto_radar.py` / `cli_qeval.py` / `cli_data_ops.py` 的先例：本模块自带
Typer 子应用与 Console，共用 helper 从 `cli_shared` 取，不反向导入 `cli`。
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console

from quantbox.cli_shared import _parse_symbols
from quantbox.paths import DATA_DIR, REPORTS_DIR

console = Console()


perp_data_app = typer.Typer(
    help="永续研究数据：contract/mark/index/funding/basis、质量审计与指纹",
    no_args_is_help=True,
)

@perp_data_app.command("update")
def perp_data_update(
    symbols: str = typer.Option("BTC/USDT", help="逗号分隔的USDT线性永续标的"),
    timeframe: str = typer.Option("1h", help="统一K线周期"),
    since: str = typer.Option("2021-01-01", help="UTC起点；早于交易所公开保留期会明确标不完整"),
    max_pages: int = typer.Option(200, min=1, help="每类数据最多分页数，达到上限后不可标ready"),
    existing_only: bool = typer.Option(
        False,
        "--existing-only",
        help="只续已有 ohlcv parquet；缺目录拒绝从 since 起新拉（防服务器长出短史语料）",
    ),
):
    """断点续传永续公共数据；不读取Demo/真实账户，也不会下单。"""
    from quantbox.data.perpetual import update_perpetual_dataset

    results = []
    for symbol in _parse_symbols(symbols, "crypto"):
        console.print(f"[bold]更新永续公共数据 {symbol} @ {timeframe}[/bold]")
        try:
            result = update_perpetual_dataset(
                symbol, timeframe=timeframe, since=since, max_pages=max_pages,
                existing_only=existing_only,
            )
        except Exception as exc:  # 单symbol失败继续输出其他结果，最终非0
            result = {"requested_symbol": symbol, "ready": False,
                      "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
        results.append(result)
    console.print_json(data={"read_only_public_data": True, "results": results})
    if not all(result.get("ready") for result in results):
        raise typer.Exit(code=2)

@perp_data_app.command("audit")
def perp_data_audit(
    symbols: str = typer.Option("BTC/USDT", help="逗号分隔标的"),
    timeframe: str = typer.Option("1h", help="K线周期"),
    exchange: str = typer.Option("okx", help="数据目录中的交易所名"),
):
    """只读审计本地永续数据，不联网。"""
    from quantbox.data.perpetual import audit_cached_dataset, dataset_dir

    reports = []
    for symbol in _parse_symbols(symbols, "crypto"):
        inst_id = symbol.split(":", 1)[0].replace("/", "-") + "-SWAP"
        folder = dataset_dir(DATA_DIR, exchange, inst_id)
        reports.append({"symbol": symbol, "folder": str(folder), **audit_cached_dataset(folder, timeframe)})
    passed = bool(reports and all(report["passed"] for report in reports))
    console.print_json(data={"passed": passed, "reports": reports})
    if not passed:
        raise typer.Exit(code=2)

@perp_data_app.command("import-funding")
def perp_data_import_funding(
    path: Path = typer.Option(..., exists=True, dir_okay=False, help="F盘上的CSV/parquet归档"),
    symbol: str = typer.Option("BTC/USDT", help="归档对应的OKX永续"),
    source_name: str = typer.Option(..., help="数据提供方名称"),
    source_url: str = typer.Option(..., help="可审计的来源页面/下载URL"),
    timestamp_column: str = typer.Option("timestamp", help="结算时间列"),
    rate_column: str = typer.Option("fundingRate", help="实际资金费率列"),
    rate_unit: str = typer.Option("decimal", help="decimal|percent|bps，必须明确单位"),
    expected_sha256: str = typer.Option(None, help="可选；提供方公布或人工锁定的源文件SHA256"),
    min_overlap: int = typer.Option(3, min=0, help="与近期OKX官方数据至少重叠并一致的点数"),
    timeframe: str = typer.Option("1h", help="刷新哪份manifest/quality"),
):
    """导入第三方多年OKX资金费归档；默认需与官方近3个月至少3点完全一致(1e-12)。"""
    from quantbox.data.perpetual import import_funding_archive

    result = import_funding_archive(
        path, symbol, source_name=source_name, source_url=source_url,
        timestamp_column=timestamp_column, rate_column=rate_column, rate_unit=rate_unit,
        expected_sha256=expected_sha256, min_overlap=min_overlap, timeframe=timeframe,
    )
    console.print_json(data=result)
    if not result["ready"]:
        raise typer.Exit(code=2)

@perp_data_app.command("fetch-funding-cdn")
def perp_data_fetch_funding_cdn(
    symbol: str = typer.Option("BTC/USDT", help="OKX USDT线性永续"),
    start: str = typer.Option("2021-01-01", help="UTC起始日"),
    end: str = typer.Option(None, help="UTC结束日，默认昨天"),
    max_workers: int = typer.Option(12, min=1, max=32, help="并发下载数"),
):
    """断点续传下载OKX官方CDN swaprate日ZIP并拼归档；只用real_funding_rate。"""
    from quantbox.data.perpetual import fetch_okx_cdn_funding

    result = fetch_okx_cdn_funding(
        symbol, start=start, end=end, max_workers=max_workers,
    )
    console.print_json(data=result)
    if result.get("errors"):
        raise typer.Exit(code=2)

@perp_data_app.command("import-funding-cdn")
def perp_data_import_funding_cdn(
    symbol: str = typer.Option("BTC/USDT", help="OKX USDT线性永续"),
    path: Path = typer.Option(None, exists=True, dir_okay=False, help="可选；默认用数据集内 funding_cdn_archive.parquet"),
    timeframe: str = typer.Option("1h", help="刷新哪份manifest/quality"),
    max_abs_rate: float = typer.Option(0.05, help="资金费率绝对值上限，默认0.05=5%%防单位错误；极端事件下可显式提高"),
):
    """导入OKX官方CDN资金费归档（白名单信任轨；不替代第三方1e-12闸）。"""
    from quantbox.data.perpetual import import_okx_cdn_funding

    result = import_okx_cdn_funding(
        symbol, archive_path=path, timeframe=timeframe, max_abs_rate=max_abs_rate,
    )
    console.print_json(data=result)
    # CDN与API之间可能有空洞，ready=false是预期；仍退出0以便流水线继续看质量报告
    if result.get("provenance", {}).get("trust_mode") != "okx_official_cdn":
        raise typer.Exit(code=2)

@perp_data_app.command("register-funding-gap")
def perp_data_register_funding_gap(
    symbol: str = typer.Option("BTC/USDT", help="OKX USDT线性永续"),
    after: str = typer.Option(..., help="空洞前最后一条结算时间，如 2025-09-07 16:00:00"),
    before: str = typer.Option(..., help="空洞后第一条结算时间，如 2026-04-07 08:00:00"),
    reason: str = typer.Option(..., help="空洞原因，如 okx_cdn_swaprate_stopped"),
    source_url: str = typer.Option(..., help="可审计来源URL（无query/凭据）"),
    timeframe: str = typer.Option("1h", help="刷新哪份manifest/quality"),
):
    """登记已核验的资金费空洞（分段连续）；不插值、不放宽第三方1e-12闸。"""
    from quantbox.data.perpetual import register_funding_known_gap

    result = register_funding_known_gap(
        symbol, after=after, before=before, reason=reason,
        source_url=source_url, timeframe=timeframe,
    )
    console.print_json(data=result)
    if not result["ready"]:
        raise typer.Exit(code=2)

@perp_data_app.command("salvage-gap-right-edge")
def perp_data_salvage_gap_right_edge(
    symbol: str = typer.Option(..., help="如 ATOM/USDT"),
    new_before: str = typer.Option(..., help="官方新露出的右沿，如 2026-05-18 08:00:00"),
    reason: str = typer.Option(..., help="改登记原因"),
    source_url: str = typer.Option(..., help="可审计来源 URL（无 query/凭据）"),
):
    """把已登记空洞右沿收到官方新露出的那一行，并补进 funding.parquet。"""
    from quantbox.data.perpetual import salvage_gap_right_edge

    result = salvage_gap_right_edge(
        symbol, new_before=new_before, reason=reason, source_url=source_url,
    )
    console.print_json(data={"ready": result.get("ready"), "gap": result.get("gap")})
    if not result.get("ready"):
        raise typer.Exit(code=2)


@perp_data_app.command("oi-update")
def perp_data_oi_update(
    ccys: str = typer.Option("BTC", help="逗号分隔的基础币，如 BTC,ETH"),
    periods: str = typer.Option("1D,1H", help="逗号分隔：1D|1H|5m"),
    sleep: float = typer.Option(0.2, min=0.0, help="分块请求间隔秒数"),
):
    """增量采集OKX rubik OI历史（第一方滑动保留期，停采即永久流失）。"""
    from quantbox.data.okx_rubik_oi import update_rubik_oi_many

    results = update_rubik_oi_many(ccys, periods=periods, sleep_s=sleep)
    ready = [item for item in results if item.get("ready")]
    console.print_json(data={"ready": len(ready), "total": len(results), "results": results})
    if len(ready) != len(results):
        raise typer.Exit(code=2)

@perp_data_app.command("market-brief")
def perp_data_market_brief(
    as_of: str = typer.Option(None, help="快照时点（缺省=本地语料最新时刻）"),
):
    """生成每日市场结构简报（只读状态分位数，不是信号；不联网）。"""
    from quantbox.market.crypto_market_structure_brief import write_brief

    result = write_brief(as_of=as_of)
    console.print_json(data=result)


@perp_data_app.command("binance-import")
def perp_data_binance_import(
    ccys: str = typer.Option("BTC,ETH", help="逗号分隔基础币（按内置映射转 Binance 符号）"),
    datasets: str = typer.Option(
        "funding,klines_1h,premium_1h,metrics_1d",
        help="逗号分隔：funding|klines_1h|premium_1h|metrics_1d",
    ),
    workers: int = typer.Option(8, min=1, max=16, help="Vision zip 并发下载数"),
    batch_files: int = typer.Option(
        250, min=1, max=2000, help="每批归档文件数；每批完成即落盘断点",
    ),
    include_delisted: bool = typer.Option(
        False, help="纳入 LUNA/SRM/FTT 等 Vision 仍保留的退市合约（只落盘，不接猎场）",
    ),
):
    """回拉 Binance 官方 Vision 归档（逐文件 sha256 校验；fapi REST 本机位 451 不可用）。"""
    from quantbox.data.binance_vision import (
        DELISTED_BINANCE_SYMBOL_MAP,
        import_vision_dataset,
    )

    ccy_list = [c.strip().upper() for c in ccys.split(",") if c.strip()]
    if include_delisted:
        extra = [c for c in DELISTED_BINANCE_SYMBOL_MAP if c not in ccy_list]
        ccy_list.extend(extra)
    dataset_list = [d.strip() for d in datasets.split(",") if d.strip()]
    results = []
    for ccy in ccy_list:
        for dataset in dataset_list:
            try:
                results.append(import_vision_dataset(
                    ccy,
                    dataset,
                    max_workers=workers,
                    allow_delisted=include_delisted,
                    batch_files=batch_files,
                    progress=lambda item: console.print_json(data={"progress": item}),
                ))
            except Exception as exc:  # 单项失败继续
                results.append({
                    "ready": False, "ccy": ccy, "dataset": dataset,
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                })
    ready = [item for item in results if item.get("ready")]
    console.print_json(data={"ready": len(ready), "total": len(results), "results": results})
    if len(ready) != len(results):
        raise typer.Exit(code=2)


@perp_data_app.command("binance-metrics-audit")
def perp_data_binance_metrics_audit():
    """只读审计 Binance 35 币 metrics/provenance/时间质量；不联网、不修复。"""
    from quantbox.data.binance_vision import audit_vision_metrics

    report = audit_vision_metrics()
    console.print_json(data=report)
    if not report["passed"]:
        raise typer.Exit(code=2)

@perp_data_app.command("gap-recheck")
def perp_data_gap_recheck(
    sample_days: int = typer.Option(6, min=1, max=30, help="每个空洞抽样的CDN日数"),
    sleep: float = typer.Option(0.1, min=0.0, help="请求间隔秒数"),
):
    """季度复检已登记funding空洞（官方CDN+REST）；有数据只标红交人工，不改登记。"""
    from quantbox.data.funding_gap_recheck import recheck_all_gaps

    report = recheck_all_gaps(sample_days=sample_days, sleep_s=sleep)
    console.print_json(data={k: report[k] for k in (
        "gaps_checked", "data_found", "inconclusive", "still_empty", "passed", "report_path",
    )})
    if not report["passed"]:
        raise typer.Exit(code=2)

@perp_data_app.command("rubik-stats-update")
def perp_data_rubik_stats_update(
    ccys: str = typer.Option("BTC", help="逗号分隔的基础币，如 BTC,ETH"),
    kinds: str = typer.Option("long_short,taker_volume", help="逗号分隔：long_short|taker_volume"),
    periods: str = typer.Option("1D,1H", help="逗号分隔：1D|1H|5m"),
    sleep: float = typer.Option(0.2, min=0.0, help="分块请求间隔秒数"),
):
    """增量采集OKX rubik 多空比/taker量（滑动保留期与OI同构，停采即流失）。"""
    from quantbox.data.okx_rubik_stats import update_rubik_stats_many

    results = update_rubik_stats_many(ccys, kinds=kinds, periods=periods, sleep_s=sleep)
    ready = [item for item in results if item.get("ready")]
    console.print_json(data={"ready": len(ready), "total": len(results), "results": results})
    if len(ready) != len(results):
        raise typer.Exit(code=2)

@perp_data_app.command("liquidation-update")
def perp_data_liquidation_update(
    families: str = typer.Option(
        "all-live",
        help="逗号分隔 instFamily，或 all-live（当前全部 live SWAP 族）",
    ),
    sleep: float = typer.Option(0.2, min=0.0, help="族间/分页请求间隔秒数"),
):
    """增量采集OKX公开强平订单（实测窗约23h，停采即永久流失）。"""
    from quantbox.data.okx_liquidations import update_liquidations_many

    results = update_liquidations_many(families, sleep_s=sleep)
    ready = [item for item in results if item.get("ready")]
    console.print_json(data={"ready": len(ready), "total": len(results), "results": results})
    if len(ready) != len(results):
        raise typer.Exit(code=2)

@perp_data_app.command("binance-liq-watch")
def perp_data_binance_liq_watch(
    seconds: float = typer.Option(0.0, min=0.0, help="0=持续运行；正数用于短时试跑"),
    max_events: int = typer.Option(0, min=0, help="0=不限制；正数收到这么多事件后退出"),
):
    """常驻采集 Binance USDS-M 强平采样流（无历史、断档记账）。"""
    from quantbox.data.binance_force_order import run_binance_liq_watch
    from quantbox.live.process_lock import AlreadyRunningError, ProcessLock

    lock = ProcessLock(DATA_DIR / "crypto_perp" / "binance_liq_watch.lock")
    try:
        lock.acquire()
    except AlreadyRunningError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    try:
        result = run_binance_liq_watch(max_seconds=seconds, max_events=max_events)
        console.print_json(data=result)
    finally:
        lock.release()


@perp_data_app.command("binance-liq-audit")
def perp_data_binance_liq_audit():
    """只读看门狗；不联网。心跳停更/盲窗开着/连接静默零事件，任一即失败。"""
    from quantbox.data.binance_force_order import audit_binance_liq

    report = audit_binance_liq()
    console.print_json(data=report)
    if not report.get("passed"):
        raise typer.Exit(code=2)


@perp_data_app.command("okx-micro-watch")
def perp_data_okx_micro_watch(
    symbols: str = typer.Option("BTC/USDT,ETH/USDT", help="逗号分隔的 OKX USDT 永续"),
    bucket_seconds: int = typer.Option(5, min=1, help="落盘执行桶秒数；默认5秒"),
    seconds: float = typer.Option(0.0, min=0.0, help="0=持续运行；正数用于短时试跑"),
    max_events: int = typer.Option(0, min=0, help="0=不限制；按来源事件数受控退出"),
    stream: str = typer.Option(
        "microstructure_ws",
        help="落盘流名：microstructure_ws=BTC/ETH 90 日执行证据流；"
        "microstructure_ws_universe=29 币研究宇宙流（各自独立目录/健康/盲窗/锁）",
    ),
):
    """常驻采集 OKX 公共 BBO/books5/taker trades；无账户、无下单。"""
    from quantbox.data.okx_microstructure import (
        normalize_inst_id,
        normalize_stream_name,
        run_okx_microstructure_watch,
        watch_lock_name,
    )
    from quantbox.live.process_lock import AlreadyRunningError, ProcessLock

    stream_name = normalize_stream_name(stream)
    inst_ids = [normalize_inst_id(symbol) for symbol in _parse_symbols(symbols, "crypto")]
    lock = ProcessLock(DATA_DIR / "crypto_perp" / watch_lock_name(stream_name))
    try:
        lock.acquire()
    except AlreadyRunningError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    try:
        result = run_okx_microstructure_watch(
            inst_ids=inst_ids,
            bucket_ms=bucket_seconds * 1000,
            max_seconds=seconds,
            max_events=max_events,
            stream=stream_name,
        )
        console.print_json(data=result)
        if not result.get("ready"):
            raise typer.Exit(code=2)
    finally:
        lock.release()


@perp_data_app.command("okx-micro-audit")
def perp_data_okx_micro_audit(
    stream: str = typer.Option(
        "microstructure_ws",
        help="要审计的流名；默认 BTC/ETH 执行证据流，宇宙流传 microstructure_ws_universe",
    ),
):
    """只读看门狗；心跳、盲窗、订阅或任一频道静默均失败。"""
    from quantbox.data.okx_microstructure import audit_okx_microstructure

    report = audit_okx_microstructure(stream=stream)
    console.print_json(data=report)
    if not report.get("passed"):
        raise typer.Exit(code=2)


@perp_data_app.command("taker-admission")
def perp_data_taker_admission(
    candidate: Path = typer.Option(
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="预注册且带自哈希的 v3 候选 JSON；不会据此下单",
    ),
    data_root: Path = typer.Option(
        DATA_DIR,
        file_okay=False,
        help="本地公共市场数据根目录",
    ),
    write_artifact: bool = typer.Option(
        False,
        "--write-artifact",
        help="把本次只读 shadow 判定写成不可变证据；默认不写",
    ),
    reports_root: Path = typer.Option(
        REPORTS_DIR,
        file_okay=False,
        help="仅在 --write-artifact 时使用的报告根目录",
    ),
):
    """以公共行情评估 taker 市价/IOC 准入；无账户、无 maker、无下单。"""
    from quantbox.market.crypto_taker_admission import (
        CryptoTakerAdmissionError,
        evaluate_taker_admission,
        load_taker_candidate,
        write_taker_admission_artifact,
    )

    try:
        sealed_candidate = load_taker_candidate(candidate)
        result = evaluate_taker_admission(sealed_candidate, root=data_root)
        artifact = None
        if write_artifact:
            artifact = str(
                write_taker_admission_artifact(result, reports_root=reports_root)
            )
    except CryptoTakerAdmissionError as exc:
        console.print_json(data={
            "observation_only": True,
            "decision": "reject",
            "error": str(exc),
            "artifact": None,
        })
        raise typer.Exit(code=2)

    console.print_json(data={
        "observation_only": True,
        "account_access": False,
        "order_entry": False,
        "maker_allowed": False,
        "artifact": artifact,
        "result": result,
    })
    if result.get("decision") != "shadow_admit":
        raise typer.Exit(code=2)


@perp_data_app.command("taker-shadow-status")
def perp_data_taker_shadow_status(
    data_root: Path = typer.Option(
        DATA_DIR,
        file_okay=False,
        help="本地 OKX 公共微观结构数据根目录",
    ),
    reports_root: Path = typer.Option(
        REPORTS_DIR,
        file_okay=False,
        help="shadow 准入证据与可选状态制品的报告根目录",
    ),
    write_artifact: bool = typer.Option(
        False,
        "--write-artifact",
        help="原子发布可重建的 shadow 状态投影；默认不写报告",
    ),
    full_audit: bool = typer.Option(
        False,
        "--full-audit",
        help="绕过派生 SQLite 索引，重新流式审计全部闭合日",
    ),
    summary_only: bool = typer.Option(
        False,
        "--summary-only",
        help="仅向终端打印紧凑摘要；完整自哈希状态仍可写入制品",
    ),
):
    """审计 taker shadow 的 90 个完整 UTC 日；无账户、无 Demo、无下单。"""
    from quantbox.market.crypto_taker_shadow import (
        CryptoTakerShadowError,
        build_taker_shadow_status,
        write_taker_shadow_status,
    )

    try:
        status = build_taker_shadow_status(
            data_root=data_root,
            reports_root=reports_root,
            use_derived_index=not full_audit,
        )
        artifact = None
        if write_artifact:
            artifact = str(write_taker_shadow_status(status, reports_root=reports_root))
    except (CryptoTakerShadowError, OSError) as exc:
        console.print_json(data={
            "observation_only": True,
            "execution_data_ready": False,
            "error": str(exc),
            "artifact": None,
        })
        raise typer.Exit(code=2)

    printed_status = status
    if summary_only:
        evidence = status.get("execution_evidence", {})
        printed_status = {
            key: status.get(key)
            for key in (
                "schema_version", "kind", "protocol_version", "generated_at",
                "status", "shadow_config_sha256", "admission_config_sha256",
                "shadow_admissions", "conclusion", "status_sha256",
            )
        }
        printed_status["execution_evidence"] = {
            "gate": evidence.get("gate"),
            "per_instrument": evidence.get("per_instrument"),
            "derived_index": evidence.get("derived_index"),
            "current_watch_health": evidence.get("current_watch_health"),
        }
    console.print_json(data={
        "observation_only": True,
        "account_access": False,
        "demo_account_access": False,
        "order_entry": False,
        "maker_allowed": False,
        "artifact": artifact,
        "status": printed_status,
    })
    if not status.get("conclusion", {}).get("execution_data_ready"):
        raise typer.Exit(code=2)


@perp_data_app.command("taker-cost-surface")
def perp_data_taker_cost_surface(
    data_root: Path = typer.Option(
        DATA_DIR,
        file_okay=False,
        help="本地 OKX 公共微观结构数据根目录",
    ),
    reports_root: Path = typer.Option(
        REPORTS_DIR,
        file_okay=False,
        help="仅在 --write-artifact 时使用的报告根目录",
    ),
    write_artifact: bool = typer.Option(
        False,
        "--write-artifact",
        help="把本次只读成本曲面写成不可变诊断制品；默认不写",
    ),
    notionals: str = typer.Option(
        "50,100,250,500,1000",
        help="USDT 名义金额网格，逗号分隔、升序、不重复",
    ),
    lookback_days: int = typer.Option(
        0,
        min=0,
        help="回看完整+当日 UTC 日数；0=使用盘上全部可读文件",
    ),
    symbols: str = typer.Option(
        "",
        help="逗号分隔的 OKX USDT 永续；默认流用准入名单 BTC/ETH，宇宙流用研究准入 29 币",
    ),
    stream: str = typer.Option(
        "microstructure_ws",
        "--stream",
        help="microstructure_ws（BTC/ETH 5 秒，准入口径）或 microstructure_ws_universe（29 币 60 秒，仅诊断）",
    ),
    summary_only: bool = typer.Option(
        False,
        "--summary-only",
        help="仅向终端打印每币每档 p50/p90/p99 与是否可晋级",
    ),
):
    """从公共执行桶估 taker 滑点曲面；无账户、无 maker、无下单、不充当 90 日门。"""
    from quantbox.data.okx_microstructure import normalize_inst_id
    from quantbox.market.crypto_taker_cost_surface import (
        CryptoTakerCostSurfaceError,
        build_taker_cost_surface,
        parse_notional_grid,
        write_taker_cost_surface,
    )

    inst_ids = None
    if symbols.strip():
        inst_ids = [normalize_inst_id(item) for item in _parse_symbols(symbols, "crypto")]
    try:
        surface = build_taker_cost_surface(
            root=data_root,
            inst_ids=inst_ids,
            notionals=parse_notional_grid(notionals),
            lookback_days=None if lookback_days == 0 else lookback_days,
            stream=stream,
        )
        artifact = None
        if write_artifact:
            artifact = str(write_taker_cost_surface(surface, reports_root=reports_root))
    except CryptoTakerCostSurfaceError as exc:
        console.print_json(data={
            "observation_only": True,
            "account_access": False,
            "order_entry": False,
            "maker_allowed": False,
            "eligible_for_promotion": False,
            "error": str(exc),
            "artifact": None,
        })
        raise typer.Exit(code=2)

    printed = surface
    if summary_only:
        printed = {
            "schema_version": surface.get("schema_version"),
            "kind": surface.get("kind"),
            "generated_at": surface.get("generated_at"),
            "data_root": surface.get("data_root"),
            "stream": surface.get("stream"),
            "sample": surface.get("sample"),
            "maturity": surface.get("maturity"),
            "instruments": [
                {
                    "inst_id": item.get("inst_id"),
                    "status": item.get("status"),
                    "detail": item.get("detail"),
                    "expected_path": item.get("expected_path"),
                    "spec_freshness": item.get("spec_freshness"),
                    "spec_age_hours": item.get("spec_age_hours"),
                    "inventory": {
                        key: (item.get("inventory") or {}).get(key)
                        for key in (
                            "files_read",
                            "closed_utc_days",
                            "incomplete_utc_days",
                            "buckets_used",
                            "buckets_excluded_blind",
                        )
                    },
                    "notionals": [
                        {
                            "notional_usdt": row.get("notional_usdt"),
                            "status": row.get("status"),
                            "unfillable_buy": row.get("unfillable_buy"),
                            "unfillable_sell": row.get("unfillable_sell"),
                            "spread_bps": row.get("spread_bps"),
                            "buy_impact_bps": row.get("buy_impact_bps"),
                            "sell_impact_bps": row.get("sell_impact_bps"),
                            "round_trip_impact_bps": row.get("round_trip_impact_bps"),
                            "all_in_conservative_round_trip_bps": row.get(
                                "all_in_conservative_round_trip_bps"
                            ),
                        }
                        for row in (item.get("notionals") or [])
                    ],
                }
                for item in surface.get("instruments") or []
            ],
        }
    console.print_json(data={
        "observation_only": True,
        "account_access": False,
        "order_entry": False,
        "maker_allowed": False,
        "eligible_for_promotion": False,
        "artifact": artifact,
        "surface": printed,
    })
    if not any(item.get("status") == "ok" for item in surface.get("instruments") or []):
        raise typer.Exit(code=2)


@perp_data_app.command("fingerprint")
def perp_data_fingerprint(
    timeframe: str = typer.Option("1h", help="纳入指纹的永续K线周期"),
):
    """打印与 qeval crypto_strategy 相同的组合内容指纹；不联网。"""
    from quantbox.research.harness import data_fingerprint

    console.print_json(data=data_fingerprint(
        "crypto_strategy", {"kind": "crypto_strategy", "timeframe": timeframe}
    ))

@perp_data_app.command("exec-update")
def perp_exec_update(
    symbols: str = typer.Option("BTC/USDT", help="逗号分隔的USDT线性永续标的"),
    max_bars: int = typer.Option(150_000, min=1, help="每条required轨的最大回填bar数"),
    no_forward: bool = typer.Option(False, help="仅回填trade/mark/index，不采一份前向快照"),
):
    """更新公开执行数据轨；不读取账户、不使用API密钥、不会下单。"""
    from quantbox.data.execution_track import update_exec_track

    results = []
    failed = False
    for symbol in _parse_symbols(symbols, "crypto"):
        try:
            manifest = update_exec_track(
                symbol, max_bars=max_bars, capture_forward=not no_forward,
            )
            results.append({
                "symbol": symbol,
                "execution_data_hash": manifest["execution_data_hash"],
                "required_tracks": manifest["required_tracks"],
                "forward_only_tracks": manifest["forward_only_tracks"],
            })
        except Exception as exc:  # one symbol must not hide the others
            failed = True
            results.append({"symbol": symbol, "error": f"{type(exc).__name__}: {exc}"})
    console.print_json(data={"public_market_data_only": True, "results": results})
    if failed:
        raise typer.Exit(code=2)

@perp_data_app.command("exec-watch")
def perp_exec_watch(
    symbols: str = typer.Option("BTC/USDT,ETH/USDT", help="逗号分隔标的"),
    cadence_seconds: int = typer.Option(60, min=10, help="前向快照采集间隔"),
    required_refresh_seconds: int = typer.Option(300, min=60, help="已收盘required轨增量刷新间隔"),
    manifest_refresh_seconds: int = typer.Option(3600, min=60, help="完整manifest重建间隔"),
    max_public_calls_per_day: int = typer.Option(8_500, min=100, help="每币每日公开请求硬预算"),
    iterations: int = typer.Option(0, min=0, help="0=持续运行；正数用于受控运行/测试"),
):
    """轻量常驻公开采集；首次历史回填请先单独运行 exec-update。"""
    from quantbox.data.crypto import make_exchange
    from quantbox.data.execution_resident import (
        REQUIRED_REFRESH_CALL_RESERVATION,
        RequestBudgetExceeded,
        collect_forward_cycle,
        consume_public_call_budget,
        load_resident_state,
        refresh_execution_manifest,
        save_resident_state,
        task_due,
    )
    from quantbox.data.execution_track import EXEC_TIMEFRAMES, REQUIRED_EXEC_TRACKS, exec_dir, update_exec_track
    from quantbox.live.process_lock import AlreadyRunningError, ProcessLock

    symbol_list = _parse_symbols(symbols, "crypto")
    exchange = make_exchange()
    lock = ProcessLock(DATA_DIR / "crypto_perp" / "exec_watch.lock")
    try:
        lock.acquire()
    except AlreadyRunningError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    cycle = 0
    try:
        while iterations == 0 or cycle < iterations:
            started = time.monotonic()
            now = pd.Timestamp.now(tz="UTC")
            cycle += 1
            max_backoff_multiplier = 1
            for symbol in symbol_list:
                folder = exec_dir(symbol)
                try:
                    result = collect_forward_cycle(
                        symbol,
                        folder=folder,
                        exchange=exchange,
                        now=now,
                        max_public_calls_per_day=max_public_calls_per_day,
                    )
                    state = load_resident_state(folder, now=now)
                    required_files_exist = all(
                        (folder / f"{track}_{tf}.parquet").exists()
                        for track in REQUIRED_EXEC_TRACKS for tf in EXEC_TIMEFRAMES
                    )
                    if required_files_exist and task_due(
                        state, "last_required_refresh_ts", required_refresh_seconds, now=now,
                    ):
                        consume_public_call_budget(
                            folder,
                            REQUIRED_REFRESH_CALL_RESERVATION,
                            limit=max_public_calls_per_day,
                            now=now,
                        )
                        update_exec_track(
                            symbol,
                            exchange=exchange,
                            max_bars=1_000,
                            capture_forward=False,
                            write_manifest=False,
                        )
                        state = load_resident_state(folder, now=now)
                        state["last_required_refresh_ts"] = now.isoformat()
                        save_resident_state(folder, state)
                    elif not required_files_exist and cycle == 1:
                        console.print(
                            f"[yellow]{symbol}: required历史轨尚未初始化；请另运行 perp-data exec-update[/yellow]"
                        )

                    state = load_resident_state(folder, now=now)
                    manifest_due = not (folder / "exec_manifest.json").exists() or task_due(
                        state, "last_manifest_refresh_ts", manifest_refresh_seconds, now=now,
                    )
                    if manifest_due:
                        manifest = refresh_execution_manifest(symbol, folder)
                        state = load_resident_state(folder, now=now)
                        state["last_manifest_refresh_ts"] = now.isoformat()
                        save_resident_state(folder, state)
                        spread = manifest["forward_only_tracks"]["bid_ask_spread"]
                        spread_text = f"{spread['status']}/{spread['rows']}rows/{spread['complete_days']}days"
                    else:
                        spread_text = "manifest-deferred"
                    failures = int(state.get("consecutive_endpoint_failures", 0))
                    if failures:
                        max_backoff_multiplier = max(max_backoff_multiplier, min(2 ** failures, 15))
                    console.print(
                        f"cycle={cycle} {symbol} append={result['append']['appended']} "
                        f"errors={result['endpoint_errors']} calls={result['public_calls_today']}/"
                        f"{result['public_call_limit']} spread={spread_text}"
                    )
                except RequestBudgetExceeded as exc:
                    console.print(f"[red]{symbol}: {exc}; 今日停止该采集进程，数据日将诚实标为不完整[/red]")
                    raise typer.Exit(code=3)
                except Exception as exc:  # visible bounded retry on the next scheduled cycle
                    max_backoff_multiplier = max(max_backoff_multiplier, 2)
                    console.print(f"[red]cycle={cycle} {symbol}: {type(exc).__name__}: {exc}[/red]")
            if iterations != 0 and cycle >= iterations:
                break
            delay = cadence_seconds * max_backoff_multiplier
            time.sleep(max(0.0, delay - (time.monotonic() - started)))
    finally:
        lock.release()

@perp_data_app.command("exec-audit")
def perp_exec_audit(
    symbols: str = typer.Option("BTC/USDT,ETH/USDT", help="逗号分隔标的"),
):
    """只读审计本地执行数据；不联网、不写盘，门槛固定为90个完整UTC自然日。"""
    from quantbox.data.execution_track import audit_execution_track_readonly

    reports = [
        audit_execution_track_readonly(symbol)
        for symbol in _parse_symbols(symbols, "crypto")
    ]
    passed = bool(reports and all(report.get("sufficient") for report in reports))
    console.print_json(data={"passed": passed, "reports": reports})
    if not passed:
        raise typer.Exit(code=2)
