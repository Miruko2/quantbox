"""A 股跨资产场内 ETF 前向纸面追踪 CLI（纯模拟、零下单、哈希链账本）。

保持模块级延迟导入（绝不在导入阶段触发 ccxt 或联网），满足 `test_cli_surface` 启动约束。
"""

from __future__ import annotations

import typer
from rich.console import Console

console = Console()
etf_paper_app = typer.Typer(
    help="etf-paper - A股跨资产场内ETF前向纸面追踪（协议 paper_etf_risk_parity_v1，纯模拟、零下单）",
    no_args_is_help=True,
)


@etf_paper_app.command("init")
def etf_paper_init():
    """登记冻结协议并初始化哈希链纸面账本（幂等，不覆盖已有账本）。"""
    from quantbox.research.etf_paper import EtfPaperError, register_paper_ledger

    try:
        res = register_paper_ledger()
    except EtfPaperError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    console.print_json(data=res)


@etf_paper_app.command("status")
def etf_paper_status():
    """只读查看 ETF 纸面账本完整性、当前权益、持仓、基准与 QDII 溢价守卫状态。"""
    from quantbox.research.etf_paper import paper_status

    res = paper_status()
    console.print_json(data=res)
    if res.get("status") == "invalid":
        raise typer.Exit(code=2)


@etf_paper_app.command("update-data")
def etf_paper_update_data():
    """刷新本地 data/etf/ 7 支旗舰 ETF 后复权日线并校验清单哈希。"""
    from quantbox.data.etf import sync_etf_universe

    manifest = sync_etf_universe()
    console.print_json(
        data={
            "status": "updated",
            "corpus_sha256": manifest["corpus_sha256"],
            "updated_at_utc": manifest["updated_at_utc"],
            "symbols": {
                sym: {
                    "source": info["source"],
                    "end_date": info["end_date"],
                    "rows": info["rows"],
                }
                for sym, info in manifest["files"].items()
            },
        }
    )


@etf_paper_app.command("plan")
def etf_paper_plan(
    capital: float = typer.Option(0.0, help="自定义预览本金（人民币）；0 表示读账本当前权益或默认 100000"),
):
    """只读预览当前收盘信号、实时 QDII 溢价守卫与 100 股整数手调仓计划（不写账本）。"""
    from quantbox.research.etf_paper import EtfPaperError, build_paper_plan

    try:
        res = build_paper_plan(capital_override_rmb=capital if capital > 0 else None)
    except EtfPaperError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    console.print_json(data=res)


@etf_paper_app.command("cycle")
def etf_paper_cycle(
    refresh: bool = typer.Option(True, "--refresh/--no-refresh", help="周期前是否先刷新本地 ETF 数据"),
    auto_init: bool = typer.Option(False, help="若账本尚未初始化，是否自动登记初始化"),
):
    """执行一次幂等前向纸面周期：刷新数据 -> 到期开盘成交 -> 收盘盯市 -> 写入不可变快照与哈希链。"""
    from quantbox.research.etf_paper import EtfPaperError, run_paper_cycle

    try:
        res = run_paper_cycle(refresh_data=refresh, auto_register=auto_init)
    except EtfPaperError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    console.print_json(data=res)
