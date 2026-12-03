"""perp-demo OKX 模拟盘（Demo Trading）子命令。

从 quantbox/cli.py 拆出：主 CLI 曾达 3400+ 行 / 66 个命令。这里**只搬迁**，不改任何
命令名、选项名和行为（`tests/test_cli_surface.py` 对整个命令面做快照）。

与 `cli_qeval` / `cli_data_ops` / `cli_perp_data` 的区别：那几个是命名空间子应用
（`add_typer`），而这 6 个是**顶层命令**（`perp-demo`、`perp-demo-status` …）。
顶层命令没法用 `add_typer` 承载而不改名，所以这里的函数不带装饰器，由 `register(app)`
把完全相同的 `@app.command(...)` 重新贴回去。

`register(app)` 的**调用位置有意义**：Typer 的 `TyperGroup.list_commands` 返回声明顺序
而非字母序，因此 cli.py 里这一行必须留在原来 `perp_demo` 定义的位置（`paper` 之后、
`live` 之前），否则 `--help` 的命令顺序会变。
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console

from quantbox.cli_shared import _parse_params, _parse_symbols
from quantbox.strategies import STRATEGIES

console = Console()


def perp_demo(
    symbols: str = typer.Option(
        "BTC/USDT",
        help="首阶段建议单币；可显式传逗号分隔列表",
    ),
    strategy: str = typer.Option("donchian"),
    timeframe: str = typer.Option(
        "1h",
        help="单一K线周期；多周期仓位归属未完成前禁止混跑",
    ),
    leverage: float = typer.Option(5.0, min=2.0, max=20.0),
    config: str = typer.Option(None, help="OKX Demo密钥文件(默认 okx_demo_config.json)"),
    params: str = typer.Option(None, help="策略参数JSON"),
    once: bool = typer.Option(False, help="只运行一轮"),
    websocket: bool = typer.Option(True, "--websocket/--no-websocket", help="启用C0-D只读WS监测"),
):
    """OKX模拟交易环境的永续合约多空；不会连接真实资金。"""
    from quantbox.live.guards import default_futures_guards
    from quantbox.live.okx_perp import OkxPerpDemoBroker
    from quantbox.live.process_lock import AlreadyRunningError, ProcessLock
    from quantbox.live.runner import LiveRunner
    from quantbox.paths import LOGS_DIR, ROOT

    cfg_path = Path(config) if config else ROOT / "okx_demo_config.json"
    if not cfg_path.exists():
        console.print(
            f'[red]缺少 {cfg_path}，格式: '
            '{"api_key":"...","secret":"...","passphrase":"..."}[/red]'
        )
        raise typer.Exit(code=1)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    required = [key for key in ("api_key", "secret", "passphrase") if not cfg.get(key)]
    if required:
        console.print(f"[red]Demo配置缺少字段: {', '.join(required)}[/red]")
        raise typer.Exit(code=1)

    symbol_list = _parse_symbols(symbols)
    if timeframe not in {"1m", "5m", "15m", "30m", "1h", "4h", "1d"}:
        console.print(f"[red]不支持的K线周期: {timeframe}[/red]")
        raise typer.Exit(code=1)
    # R2.1-C2: 只有 Donchian 已把策略自然止损接入 StopPlan。其余 legacy 策略直接
    # buy/sell，挂 AccountRiskGuard 后只会被拒；不允许以“能启动”冒充“可交易”。
    if strategy != "donchian":
        console.print(
            f"[red]perp-demo 当前只允许已接入 StopPlan 的 donchian；"
            f"{strategy} 尚未完成回测/live 同源风险开仓，拒绝启动。[/red]"
        )
        raise typer.Exit(code=1)
    strategy_params = _parse_params(params)
    strategy_params["risk_managed_entry"] = True

    lock = ProcessLock(LOGS_DIR / "perp_demo.lock")
    try:
        lock.acquire()
    except AlreadyRunningError:
        console.print("[red]已有一个OKX Demo实例在运行，拒绝重复启动。[/red]")
        raise typer.Exit(code=2)

    # C0-C: 先加载持久状态，把已确认 algoId 和请求前落盘的 algoClOrdId
    # 一起传给 broker，覆盖“交易所接受后、algoId 落盘前崩溃”的窗口。
    from quantbox.live.state import load_state
    from quantbox.paths import LOGS_DIR as _LOGS_DIR

    state_path = _LOGS_DIR / "perp_demo_state.json"
    prior_state = load_state(state_path)
    managed_algo_ids = set(prior_state.algo_stop_ids.values()) if prior_state else set()
    managed_algo_cl_ord_ids = (
        {
            mp.algo_cl_ord_id
            for mp in prior_state.managed_positions.values()
            if mp.algo_cl_ord_id
        }
        if prior_state
        else set()
    )
    try:
        broker = OkxPerpDemoBroker(
            cfg["api_key"],
            cfg["secret"],
            cfg["passphrase"],
            symbol_list,
            leverage=leverage,
            managed_algo_ids=managed_algo_ids,
            managed_algo_cl_ord_ids=managed_algo_cl_ord_ids,
            execution_metrics_path=LOGS_DIR / "execution_metrics.jsonl",
        )
    except Exception:
        lock.release()
        raise
    if getattr(broker, "_skipped_symbols", None):
        console.print(
            f"[yellow]已跳过无USDT永续的标的: {', '.join(broker._skipped_symbols)}[/yellow]"
        )
    symbol_list = list(broker.market_symbols.keys())
    if not symbol_list:
        console.print("[red]过滤后无可用永续标的[/red]")
        lock.release()
        raise typer.Exit(code=1)
    guards = default_futures_guards(symbol_list, leverage=leverage)
    ws_monitor = None
    if websocket and not once:
        from quantbox.live.okx_ws import OkxWsMonitor

        ws_monitor = OkxWsMonitor(
            cfg["api_key"],
            cfg["secret"],
            cfg["passphrase"],
            list(broker.market_symbols.values()),
            event_log=LOGS_DIR / "ws_events.jsonl",
            status_path=LOGS_DIR / "ws_status.json",
        )
    # R2.1-B: 账户运行时风控器接入生产 futures 开仓路径。开仓在 broker.submit 之前
    # 必须先经 authorize_open 拿到账户级 ALLOW 预留（reduceOnly/平仓放行）。
    from quantbox.risk.account_guard import AccountRiskGuard

    account_guard = AccountRiskGuard()
    try:
        runner = LiveRunner(
            symbol_list,
            STRATEGIES[strategy](strategy_params),
            broker,
            timeframe=timeframe,
            exchange_id="okx",
            guards=guards,
            leverage=leverage,
            data_symbols=broker.market_symbols,
            strategy_name=strategy,
            state_path=state_path,
            ws_monitor=ws_monitor,
            account_guard=account_guard,
        )
    except Exception:
        lock.release()
        raise
    console.print(
        f"[bold yellow]OKX Demo永续: {len(symbol_list)}币 {symbol_list[:4]}... "
        f"@ {timeframe} | {leverage:g}x逐仓 | 非真实资金[/bold yellow]"
    )
    console.print(
        "[yellow]保护止损托管在交易所(原生算法单)；持久状态+下单幂等(C0-C)。"
        f"WS监测={'开启' if ws_monitor else '关闭'}；本入口不得用于真实资金。[/yellow]"
    )
    warn = getattr(broker, "_non_usdt_warning", None) or []
    if warn:
        console.print(
            f"[yellow]账户另有非USDT余额({', '.join(warn)})；永续风控只按USDT权益计算。[/yellow]"
        )
    console.print(
        f"USDT可用 {broker.cash():,.2f} | USDT权益 {broker.equity({}):,.2f} | "
        f"持仓 {sum(1 for q in (broker.position_qty(s) for s in symbol_list) if abs(q) > 1e-12)} 个"
    )
    # C0-A: 启动时对账持仓 vs 交易所算法止损；孤儿/不匹配 fail-closed 拒绝启动。
    try:
        runner.reconcile_on_start()
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]启动对账失败，拒绝启动: {exc}[/bold red]")
        console.print(
            "[yellow]可用 perp-demo-status 查看脱敏状态，或 perp-demo-fix-stops 清理孤儿单。[/yellow]"
        )
        lock.release()
        raise typer.Exit(code=3)
    try:
        if once:
            runner.run_once()
            console.print(f"本轮完成。可用保证金: {broker.cash():,.2f} USDT")
        else:
            runner.run_forever()
    finally:
        try:
            try:
                broker.refresh_account()
                held = [s for s in symbol_list if abs(broker.position_qty(s)) > 1e-12]
                if held:
                    console.print(
                        f"[bold red]监控已停止，但Demo仍有持仓: {', '.join(held)}。"
                        "原生止损仍在交易所托管；请到OKX Demo检查，或运行 perp-demo-close --yes。[/bold red]"
                    )
            except Exception as exc:  # noqa: BLE001 停止阶段不能因网络故障掩盖原退出原因
                console.print(f"[red]监控已停止，无法复查Demo持仓: {exc}[/red]")
        finally:
            lock.release()

def perp_demo_supervise(
    symbols: str = typer.Option("BTC/USDT"),
    strategy: str = typer.Option("donchian"),
    timeframe: str = typer.Option("1h"),
    leverage: float = typer.Option(5.0, min=2.0, max=20.0),
    config: str = typer.Option(None, help="OKX Demo密钥文件(默认 okx_demo_config.json)"),
    params: str = typer.Option(None, help="策略参数JSON"),
    websocket: bool = typer.Option(True, "--websocket/--no-websocket"),
    max_restarts: int = typer.Option(3, min=0, max=10),
    backoff_base_s: float = typer.Option(5.0, min=1.0, max=300.0),
    enable: bool = typer.Option(False, "--enable", help="显式启用有限自动重启"),
):
    """有限、fail-closed 的 OKX Demo 监督器；默认关闭，绝不连接真实资金。"""
    import sys

    from quantbox.live.restarter import supervise
    from quantbox.live.state import load_state
    from quantbox.live.status import gather_perp_demo_status
    from quantbox.paths import LOGS_DIR, ROOT

    if not enable:
        console.print(
            "[red]自动重启默认关闭。确认仅监督OKX Demo请加 --enable；"
            "真实资金入口不存在。[/red]"
        )
        raise typer.Exit(code=1)
    cfg_path = Path(config) if config else ROOT / "okx_demo_config.json"
    if not cfg_path.exists():
        console.print(f"[red]缺少 {cfg_path}[/red]")
        raise typer.Exit(code=1)
    symbol_list = _parse_symbols(symbols)
    state_path = LOGS_DIR / "perp_demo_state.json"
    child_command = [
        sys.executable,
        "-m",
        "quantbox.cli",
        "perp-demo",
        "--symbols",
        symbols,
        "--strategy",
        strategy,
        "--timeframe",
        timeframe,
        "--leverage",
        str(leverage),
        "--config",
        str(cfg_path),
    ]
    if params:
        child_command.extend(["--params", params])
    child_command.append("--websocket" if websocket else "--no-websocket")

    console.print(
        f"[bold yellow]OKX Demo有限监督器：{symbols} {timeframe} {leverage:g}x；"
        f"最多重启{max_restarts}次，初始退避{backoff_base_s:g}s。[/bold yellow]"
    )
    console.print(
        "[yellow]每次启动/重启前都会只读核验仓位、普通单、原生止损覆盖和state所有权；"
        "任一未知/不一致立即停止，不会盲目拉起。[/yellow]"
    )
    code = supervise(
        child_command,
        status_provider=lambda: gather_perp_demo_status(
            cfg_path, symbol_list, leverage
        ),
        state_provider=lambda: load_state(state_path),
        event_log=LOGS_DIR / "perp_demo_restarter.jsonl",
        max_restarts=max_restarts,
        backoff_base_s=backoff_base_s,
    )
    if code == 3:
        console.print(
            "[bold red]监督器安全预检失败，已停止且不会继续重启。"
            "请运行 perp-demo-status --json 人工检查。[/bold red]"
        )
    raise typer.Exit(code=code)

def perp_demo_ws_check(
    symbols: str = typer.Option("BTC/USDT"),
    config: str = typer.Option(None, help="OKX Demo密钥文件(默认 okx_demo_config.json)"),
    seconds: float = typer.Option(20.0, min=5.0, max=60.0),
):
    """只读验证OKX Demo私有positions与公共ticker WebSocket；不下单。"""
    import threading
    import time

    from quantbox.live.okx_ws import OkxWsMonitor
    from quantbox.live.process_lock import AlreadyRunningError, ProcessLock
    from quantbox.paths import LOGS_DIR, ROOT

    lock = ProcessLock(LOGS_DIR / "perp_demo.lock")
    try:
        lock.acquire()
    except AlreadyRunningError:
        console.print("[red]perp-demo正在运行，拒绝另开WS验收连接。[/red]")
        raise typer.Exit(code=2)
    finally:
        lock.release()

    cfg_path = Path(config) if config else ROOT / "okx_demo_config.json"
    if not cfg_path.exists():
        console.print(f"[red]缺少 {cfg_path}[/red]")
        raise typer.Exit(code=1)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    required = [k for k in ("api_key", "secret", "passphrase") if not cfg.get(k)]
    if required:
        console.print(f"[red]Demo配置缺少字段: {', '.join(required)}[/red]")
        raise typer.Exit(code=1)
    market_symbols = [
        symbol if ":" in symbol else f"{symbol}:USDT"
        for symbol in _parse_symbols(symbols)
    ]
    private_seen = threading.Event()
    ticker_seen = threading.Event()

    def on_event(kind: str, payload: dict) -> None:
        if kind in {"position", "positions_snapshot"}:
            private_seen.set()
        elif kind == "ticker":
            ticker_seen.set()

    monitor = OkxWsMonitor(
        cfg["api_key"], cfg["secret"], cfg["passphrase"], market_symbols,
        event_log=LOGS_DIR / "ws_events.jsonl",
        status_path=LOGS_DIR / "ws_status.json",
    )
    monitor.set_callbacks(on_event, None)
    console.print(f"[yellow]只读WS验收 {market_symbols}，最多等待 {seconds:g}s；不会下单。[/yellow]")
    deadline = time.time() + seconds
    monitor.start()
    try:
        while time.time() < deadline and not (private_seen.is_set() and ticker_seen.is_set()):
            time.sleep(0.2)
    finally:
        monitor.stop()
    if not private_seen.is_set() or not ticker_seen.is_set():
        console.print(
            f"[red]WS验收超时：private_positions={private_seen.is_set()} "
            f"public_ticker={ticker_seen.is_set()}[/red]"
        )
        raise typer.Exit(code=3)
    console.print("[green]WS只读验收通过：private positions + public ticker 均收到事件。[/green]")

def perp_demo_close(
    symbols: str = typer.Option(
        "majors",
        help="需要纳入账户视图的标的；未列出但仍有仓位会拒绝执行",
    ),
    leverage: float = typer.Option(5.0, min=2.0, max=20.0),
    config: str = typer.Option(None, help="OKX Demo密钥文件(默认 okx_demo_config.json)"),
    yes: bool = typer.Option(False, "--yes", help="确认执行紧急平仓"),
):
    """OKX Demo 紧急一键平仓（非真实资金）。存在未托管仓/挂单时 fail-closed。"""
    from quantbox.live.okx_perp import OkxPerpDemoBroker
    from quantbox.live.state import load_state
    from quantbox.paths import LOGS_DIR, ROOT

    if not yes:
        console.print("[red]将市价平掉Demo账户全部托管仓位。确认请加 --yes[/red]")
        raise typer.Exit(code=1)

    cfg_path = Path(config) if config else ROOT / "okx_demo_config.json"
    if not cfg_path.exists():
        console.print(f"[red]缺少 {cfg_path}[/red]")
        raise typer.Exit(code=1)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    symbol_list = _parse_symbols(symbols)
    state_path = LOGS_DIR / "perp_demo_state.json"
    state = load_state(state_path)
    managed_symbols = set(state.managed_positions) if state else set()
    managed_algo_ids = set(state.algo_stop_ids.values()) if state else set()
    managed_algo_cl_ord_ids = (
        {
            mp.algo_cl_ord_id
            for mp in state.managed_positions.values()
            if mp.algo_cl_ord_id
        }
        if state
        else set()
    )
    broker = OkxPerpDemoBroker(
        cfg["api_key"],
        cfg["secret"],
        cfg["passphrase"],
        symbol_list,
        leverage=leverage,
        managed_algo_ids=managed_algo_ids,
        managed_algo_cl_ord_ids=managed_algo_cl_ord_ids,
        configure_account=False,
    )
    if getattr(broker, "_skipped_symbols", None):
        console.print(
            f"[yellow]已跳过无USDT永续的标的: {', '.join(broker._skipped_symbols)}[/yellow]"
        )
    try:
        fills, cancelled = broker.emergency_close_managed(
            managed_symbols,
            managed_algo_ids,
            managed_algo_cl_ord_ids,
        )
    except Exception as exc:  # noqa: BLE001 紧急出口必须给明确失败而不是留下未知状态
        console.print(f"[bold red]紧急平仓/清理失败: {exc}[/bold red]")
        raise typer.Exit(code=2)
    for fill in fills:
        console.print(
            f"[green]已平 {fill.side.value} {fill.symbol} x{fill.qty:g} @ {fill.price:.4f}[/green]"
        )
    if state:
        # 账户确认全空后删除本轮运行状态，避免 drill/旧策略的 config_hash
        # 阻塞下一次按新配置启动。只删除固定的 Demo 运行状态文件。
        state_path.unlink(missing_ok=True)
    console.print(
        f"[bold]紧急清理完成：平仓 {len(fills)} 笔，撤原生止损 {cancelled} 笔；"
        f"账户已复核全空。可用保证金: {broker.cash():,.2f}[/bold]"
    )

def _load_demo_broker(config: str, symbols: str, leverage: float):
    """共享：加载 OKX Demo broker（只读查询与修复命令复用）。不打印密钥。"""
    from quantbox.live.okx_perp import OkxPerpDemoBroker
    from quantbox.paths import ROOT

    cfg_path = Path(config) if config else ROOT / "okx_demo_config.json"
    if not cfg_path.exists():
        console.print(f"[red]缺少 {cfg_path}[/red]")
        raise typer.Exit(code=1)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    required = [key for key in ("api_key", "secret", "passphrase") if not cfg.get(key)]
    if required:
        console.print(f"[red]Demo配置缺少字段: {', '.join(required)}[/red]")
        raise typer.Exit(code=1)
    symbol_list = _parse_symbols(symbols)
    broker = OkxPerpDemoBroker(
        cfg["api_key"], cfg["secret"], cfg["passphrase"],
        symbol_list, leverage=leverage, configure_account=False,
    )
    return broker, symbol_list

def perp_demo_status(
    symbols: str = typer.Option("majors", help="纳入账户视图的标的"),
    leverage: float = typer.Option(5.0, min=2.0, max=20.0),
    config: str = typer.Option(None, help="OKX Demo密钥文件(默认 okx_demo_config.json)"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化JSON"),
):
    """OKX Demo 只读状态汇总（非真实资金）。脱敏：订单ID只显示尾号。

    汇总进程锁、心跳新鲜度、持仓、普通挂单、pending算法止损、USDT权益、本地托管止损覆盖、告警。
    无凭证/断网给结构化错误，不误报"空仓"。
    """
    from quantbox.live.status import gather_perp_demo_status
    from quantbox.paths import ROOT

    cfg_path = Path(config) if config else ROOT / "okx_demo_config.json"
    symbol_list = _parse_symbols(symbols)
    status = gather_perp_demo_status(cfg_path, symbol_list, leverage)

    if json_out:
        print(json.dumps(status, ensure_ascii=False, indent=2, default=str))
    else:
        if not status["ok"]:
            console.print(f"[red]状态查询失败: {status['error']}[/red]")
        else:
            console.print("[bold]OKX Demo 状态（脱敏）[/bold]")
            console.print(f"进程运行中: {status.get('process_running')} | 心跳陈旧: {status.get('heartbeat_stale')}")
            eq = status.get('usdt_equity', 0)
            cash = status.get('usdt_cash', 0)
            console.print(f"USDT权益: {eq:,.2f} | 可用: {cash:,.2f}" if isinstance(eq, (int, float)) else f"USDT权益: {eq}")
            console.print(f"持仓: {status.get('positions', [])}")
            console.print(f"普通挂单: {status.get('open_orders', [])}")
            console.print(f"pending算法止损: {status.get('pending_algo_stops', [])}")
            console.print(f"本地托管止损: {status.get('managed_stops', [])}")
            cov = status.get('native_stop_coverage', {})
            console.print(f"止损覆盖: covered={cov.get('covered',0)} uncovered={cov.get('uncovered',0)}")
            reliability = status.get("reliability_history") or {}
            console.print(
                "长期可靠性证据: "
                f"status={reliability.get('status')} "
                f"chain={reliability.get('valid_chain')} "
                f"samples={reliability.get('samples', 0)} "
                f"sessions={reliability.get('sessions', 0)} "
                f"span={reliability.get('calendar_span_hours', 0):g}h"
            )
            alerts = status.get('alerts', [])
            if alerts:
                for a in alerts:
                    color = {"critical": "red", "warn": "yellow", "info": "cyan"}.get(a.get("level"), "white")
                    console.print(f"[{color}][{a.get('level','').upper()}] {a.get('message')}[/{color}]")
    code = 0 if status["ok"] else 1
    raise typer.Exit(code=code)

def perp_demo_fix_stops(
    symbols: str = typer.Option("majors", help="纳入账户视图的标的"),
    leverage: float = typer.Option(5.0, min=2.0, max=20.0),
    config: str = typer.Option(None, help="OKX Demo密钥文件(默认 okx_demo_config.json)"),
    yes: bool = typer.Option(False, "--yes", help="确认执行清理"),
):
    """OKX Demo 孤儿算法止损清理（非真实资金，名称明确，带二次确认）。

    只撤销无对应仓位的孤儿算法止损单；不自动平外部仓。每步先只读列出再确认。
    """
    broker, symbol_list = _load_demo_broker(config, symbols, leverage)
    try:
        rec = broker.reconcile_native_stops(symbol_list)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]对账失败: {exc}[/red]")
        raise typer.Exit(code=1)

    console.print(f"[bold]对账结果（脱敏）:[/bold] {rec.summary()}")
    if rec.ok:
        console.print("[green]对账干净，无需修复。[/green]")
        raise typer.Exit(code=0)

    orphan_stops = rec.orphan_stops
    if not orphan_stops:
        console.print(
            "[yellow]无孤儿算法止损可清理；存在孤儿仓或不匹配，需人工到OKX Demo处理。[/yellow]"
        )
        raise typer.Exit(code=2)

    console.print("[yellow]以下孤儿算法止损单将被撤销:[/yellow]")
    for s in orphan_stops:
        console.print(f"  instId={s.get('instId')} algoId=...{s.get('algoIdTail', s.get('algoId',''))[-8:]} sz={s.get('sz')}")

    if not yes:
        console.print("[red]确认撤销请加 --yes[/red]")
        raise typer.Exit(code=1)

    from quantbox.live.okx_perp import NativeStop
    cancelled = 0
    for s in orphan_stops:
        stop = NativeStop(
            algo_id=str(s.get("algoId", "")),
            algo_cl_ord_id="",
            symbol="",
            market_symbol="",
            inst_id=str(s.get("instId", "")),
            side=str(s.get("side", "")),
            pos_side="net",
            trigger_px=float(s.get("slTriggerPx") or 0),
            trigger_px_type=str(s.get("slTriggerPxType") or "last"),
            qty_contracts=float(s.get("sz") or 0),
            reduce_only=True,
            created_at=0.0,
        )
        try:
            broker.cancel_stop_loss(stop)
            cancelled += 1
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]撤销 {s.get('algoId','')[-8:]} 失败: {exc}[/red]")
    console.print(f"[bold]已撤销 {cancelled}/{len(orphan_stops)} 个孤儿算法止损。[/bold]")


def register(app: typer.Typer) -> None:
    """把这 6 个顶层命令注册回主 app。

    顺序即 `--help` 的显示顺序（Typer 保留声明顺序），与拆分前一致。
    """
    app.command("perp-demo")(perp_demo)
    app.command("perp-demo-supervise")(perp_demo_supervise)
    app.command("perp-demo-ws-check")(perp_demo_ws_check)
    app.command("perp-demo-close")(perp_demo_close)
    app.command("perp-demo-status")(perp_demo_status)
    app.command("perp-demo-fix-stops")(perp_demo_fix_stops)
