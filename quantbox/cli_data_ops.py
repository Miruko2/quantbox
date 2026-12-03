"""数据同步 / 不可重建数据归档 / 假设注册表 三个只读运维子命令。

从 quantbox/cli.py 拆出：主 CLI 曾达 3400+ 行 / 66 个命令，把 A 股、Crypto、
执行轨、qeval 与运维命令混在一个上帝模块里。这里**只搬迁**，不改任何命令名、
选项名和行为（`tests/test_cli_surface.py` 对整个命令面做快照，
`tests/test_handoff_commands.py` 另外校验交接文档里的固定命令）。

拆分方式沿用 `cli_crypto_radar.py` / `cli_qeval.py`：本模块自带 Typer 子应用与
Console，由 cli.py `add_typer` 注册，因此不产生循环导入。
"""

from __future__ import annotations

import json
import os as _os
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from quantbox.paths import DATA_DIR

console = Console()
DATA_ROOT = DATA_DIR
REPO_ROOT = DATA_DIR.parent


data_archive_app = typer.Typer(
    help="不可重建数据归档（只读源数据；不接任何第三方存储）",
    no_args_is_help=True,
)

@data_archive_app.command("create")
def data_archive_create(
    out: Path = typer.Option(
        None, "--out", help="归档输出目录；默认 ~/quantbox-backups（仓库外）",
    ),
    category: list[str] = typer.Option(
        None, "--category",
        help="只归档指定类别（可重复）；默认全部不可重建类别",
    ),
):
    """打包 PIT/事件/前向台账/执行轨/治理状态并写逐文件 SHA256 清单。

    行情不进归档（可重下）；归档不覆盖同名文件，空归档直接 fail-closed。
    """
    from quantbox.production.data_archive import DataArchiveError, build_archive

    try:
        result = build_archive(
            REPO_ROOT, out or _default_archive_dir(),
            categories=tuple(category) if category else None,
        )
    except DataArchiveError as exc:
        console.print(f"[red]归档 fail-closed: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    manifest = result["manifest"]
    table = Table(title="归档内容(按类别)")
    for col in ["类别", "文件数", "大小"]:
        table.add_column(col)
    for name, totals in manifest["totals"].items():
        table.add_row(name, str(totals["files"]), f"{totals['bytes'] / 1e6:.1f} MB")
    console.print(table)
    console.print(
        f"归档: {result['archive']}  ({manifest['archive_bytes'] / 1e6:.1f} MB)"
    )
    console.print(f"清单: {result['manifest_path']}")
    console.print(f"archive_sha256={manifest['archive_sha256']}")
    console.print(
        "[yellow]本机副本 ≠ 异地备份：请再把这两个文件复制到另一处物理介质。"
        "行情类数据未纳入（可重下），清单里 excluded_with_reason 有说明。[/yellow]"
    )

@data_archive_app.command("pull-server")
def data_archive_pull_server(
    out: Path = typer.Option(None, "--out", help="归档输出目录"),
    identity: Path = typer.Option(
        None, "--identity", help="SSH 私钥；默认读 ~/.quantbox/rainyun-deploy.json",
    ),
    target: str = typer.Option(None, "--target", help="user@host；默认读同一配置"),
    remote_root: str = typer.Option("/opt/quantbox", "--remote-root"),
):
    """只读拉取服务器上的不可重建数据（PIT/事件/前向台账/执行轨/观察 artifact）。

    服务器上不落任何文件（tar 流式传回），清单用服务器自己算的 sha256sum，
    落地后立刻双端校验，不一致即 fail-closed。
    """
    from quantbox.production.data_archive import DataArchiveError, pull_server_archive

    cfg_path = Path.home() / ".quantbox" / "rainyun-deploy.json"
    ssh_target, key = target, identity
    if (ssh_target is None or key is None) and cfg_path.is_file():
        # 该配置由 Windows 脚本生成，可能带 UTF-8 BOM。
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        ssh_target = ssh_target or f"{cfg.get('user')}@{cfg.get('host')}"
        key = key or Path(
            _os.path.expandvars(str(cfg.get("identityFile") or ""))
        )
    if not ssh_target or not key:
        console.print(
            "[red]缺少 --target/--identity，且 ~/.quantbox/rainyun-deploy.json 不可用[/red]"
        )
        raise typer.Exit(code=2)

    console.print(f"[dim]从 {ssh_target}:{remote_root} 只读拉取（可能需要几分钟）...[/dim]")
    try:
        result = pull_server_archive(
            ssh_target=ssh_target, identity=key,
            out_dir=out or _default_archive_dir(), remote_root=remote_root,
        )
    except DataArchiveError as exc:
        console.print(f"[red]拉取 fail-closed: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    manifest = result["manifest"]
    console.print(
        f"归档: {result['archive']}  ({manifest['archive_bytes'] / 1e6:.1f} MB, "
        f"{manifest['file_count']} 文件)"
    )
    console.print(f"清单: {result['manifest_path']}")
    console.print(f"archive_sha256={manifest['archive_sha256']}")
    live = manifest.get("appended_while_copying") or []
    console.print(
        f"[green]双端校验: {manifest['server_verified_files']}/{manifest['file_count']} "
        "个文件的 SHA 与服务器计算结果一致。[/green]"
    )
    if live:
        console.print(
            f"[dim]{len(live)} 个文件在拷贝期间仍被常驻采集器追加（如 "
            f"{live[0]}），按拷贝中途时点保存；这是逐文件时点副本，不是全局原子快照。[/dim]"
        )
    console.print(
        "[yellow]本机副本 ≠ 异地备份：请再复制到另一处物理介质。[/yellow]"
    )

@data_archive_app.command("verify")
def data_archive_verify(
    archive: Path = typer.Argument(None, help="归档路径；留空校验最新一份"),
    out: Path = typer.Option(None, "--out", help="归档目录（配合留空 archive 用）"),
):
    """独立校验归档：归档自身 SHA + 每个成员文件 SHA 与清单一致。"""
    from quantbox.production.data_archive import list_archives, verify_archive

    target = archive
    directory = out or _default_archive_dir()
    if target is None:
        rows = list_archives(directory)
        if not rows:
            console.print(f"[yellow]{directory} 下没有归档[/yellow]")
            raise typer.Exit(code=1)
        target = Path(directory) / rows[0]["archive"]

    result = verify_archive(target)
    if result["valid"]:
        console.print(
            f"[green]OK[/green] {target} "
            f"({result['checked_files']}/{result['expected_files']} 文件校验通过)"
        )
        return
    console.print(f"[red]INVALID[/red] {target}")
    for err in result["errors"][:20]:
        console.print(f"  - {err}")
    if len(result["errors"]) > 20:
        console.print(f"  ... 另有 {len(result['errors']) - 20} 项")
    raise typer.Exit(code=2)

@data_archive_app.command("list")
def data_archive_list(
    out: Path = typer.Option(None, "--out", help="归档目录"),
):
    """列出已有归档与年龄（判断备份是否过期）。"""
    from quantbox.production.data_archive import list_archives

    rows = list_archives(out or _default_archive_dir())
    if not rows:
        console.print("[yellow]没有归档：不可重建数据当前只有单点副本[/yellow]")
        raise typer.Exit(code=1)
    table = Table(title="不可重建数据归档")
    for col in ["归档", "大小", "创建时间(UTC)", "年龄(天)", "清单"]:
        table.add_column(col)
    for row in rows:
        table.add_row(
            row["archive"], f"{row['bytes'] / 1e6:.1f} MB", row["created_at"],
            str(row["age_days"]), "有" if row["manifest_present"] else "[red]缺[/red]",
        )
    console.print(table)

def _default_archive_dir() -> Path:
    from quantbox.production.data_archive import DEFAULT_OUT_DIR

    return DEFAULT_OUT_DIR

hypothesis_app = typer.Typer(
    help="预注册假设注册表与族层面多重比较控制（只读）",
    no_args_is_help=True,
)

@hypothesis_app.command("list")
def hypothesis_list():
    """列出已注册（frozen）的假设。"""
    from quantbox.research.hypothesis import HypothesisError, list_hypotheses

    try:
        specs = list_hypotheses()
    except HypothesisError as exc:
        console.print(f"[red]注册表 fail-closed: {exc}[/red]")
        raise typer.Exit(code=2) from exc
    if not specs:
        console.print("[yellow]没有已注册假设[/yellow]")
        raise typer.Exit(code=1)
    table = Table(title="预注册假设")
    for col in ["id", "市场", "horizon", "注册日", "前向起点", "判定协议"]:
        table.add_column(col)
    for spec in specs:
        table.add_row(
            spec["hypothesis_id"], spec["market"], str(spec["horizon"]),
            spec["registered_at"], spec["forward_start"], spec["decision_protocol"],
        )
    console.print(table)

@hypothesis_app.command("show")
def hypothesis_show(hypothesis_id: str = typer.Argument(...)):
    """显示单个假设描述符（含 descriptor SHA）。"""
    from quantbox.research.hypothesis import HypothesisError, load_hypothesis

    try:
        spec = load_hypothesis(hypothesis_id)
    except HypothesisError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    console.print_json(json.dumps(spec, ensure_ascii=False))

@hypothesis_app.command("family-status")
def hypothesis_family_status(
    p_value: list[str] = typer.Option(
        None, "--p-value",
        help="形如 id=0.03（可重复）；缺 p 值的成员按 1.0 计入族规模",
    ),
    as_json: bool = typer.Option(False, "--json"),
):
    """族状态与 Holm 校正后判定（只读，不构成晋级）。"""
    from quantbox.research.hypothesis import HypothesisError, family_status

    parsed: dict[str, float] = {}
    for item in p_value or []:
        if "=" not in item:
            console.print(f"[red]--p-value 需要 id=数值 形式: {item}[/red]")
            raise typer.Exit(code=2)
        key, raw = item.split("=", 1)
        try:
            parsed[key.strip()] = float(raw)
        except ValueError:
            console.print(f"[red]无法解析 p 值: {item}[/red]")
            raise typer.Exit(code=2) from None

    try:
        status = family_status(p_values=parsed or None)
    except HypothesisError as exc:
        console.print(f"[red]族状态 fail-closed: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    if as_json:
        console.print_json(json.dumps(status, ensure_ascii=False))
        return
    console.print(
        f"[bold]{status['family_id']}[/bold] alpha={status['family_alpha']} "
        f"成员={status['member_count']} 校正={status['multiple_testing_correction']} "
        f"状态={status['status']}"
    )
    table = Table(title="族成员")
    for col in ["id", "市场", "前向起点", "已积累(天)", "判定协议"]:
        table.add_column(col)
    for member in status["members"]:
        if not member.get("registered"):
            table.add_row(member["hypothesis_id"], "-", "-", "-", "[red]描述符缺失[/red]")
            continue
        table.add_row(
            member["hypothesis_id"], member["market"], member["forward_start"],
            str(member["forward_days_elapsed"]), member["decision_protocol"],
        )
    console.print(table)
    for name, decision in (status.get("decisions") or {}).items():
        mark = "[green]拒绝原假设[/green]" if decision["reject_null_after_correction"] \
            else "[yellow]不拒绝[/yellow]"
        console.print(
            f"  {name}: raw_p={decision['raw_p_value']:.4g} "
            f"holm_p={decision['holm_adjusted_p_value']:.4g} -> {mark}"
        )
    console.print(f"[dim]{status['reason']}[/dim]")
    console.print(
        "[dim]族校正只影响能否宣称显著；晋级与实盘仍需各自协议判定 + 你的授权。[/dim]"
    )

data_sync_app = typer.Typer(
    help="公开数据同步：闭合文件清单、不可变快照导入与受控 canonical 投影",
    no_args_is_help=True,
)

@data_sync_app.command("manifest")
def data_sync_manifest(
    output: Path = typer.Option(
        DATA_ROOT / "sync" / "outgoing" / "sync_manifest.json",
        help="输出 manifest；只写清单，不复制/删除原始数据",
    ),
    source: str = typer.Option(
        "rainyun-public-data",
        help="不含主机/IP/密钥的稳定来源标识",
    ),
):
    """为已闭合且审计通过的公开数据生成确定性 SHA-256 清单。"""
    from quantbox.data.sync_manifest import SyncManifestError, write_sync_manifest

    try:
        manifest = write_sync_manifest(DATA_ROOT, output, source=source)
    except SyncManifestError as exc:
        console.print(f"[red]同步清单拒绝发布: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps({
        "output": str(output),
        "snapshot_sha256": manifest["snapshot_sha256"],
        "manifest_sha256": manifest["manifest_sha256"],
        "n_files": len(manifest["files"]),
        "total_bytes": sum(item["bytes"] for item in manifest["files"]),
    }, ensure_ascii=False, indent=2))

@data_sync_app.command("freeze")
def data_sync_freeze(
    output_root: Path = typer.Option(..., "--output-root", help="/tmp 下唯一的冻结导出目录"),
    source: str = typer.Option(
        "rainyun-public-data",
        help="不含主机/IP/密钥的稳定来源标识",
    ),
):
    """把可发布公开数据物理冻结后生成 manifest，供跨机传输。"""
    from quantbox.data.sync_manifest import SyncManifestError, freeze_public_sync_snapshot

    try:
        result = freeze_public_sync_snapshot(DATA_ROOT, output_root, source=source)
    except SyncManifestError as exc:
        console.print(f"[red]冻结同步快照失败: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@data_sync_app.command("discard-freeze")
def data_sync_discard_freeze(
    output_root: Path = typer.Option(..., "--output-root", help="待清理的 /tmp 冻结导出目录"),
):
    """只清理带有效 marker、名称受限且位于系统临时根的冻结导出。"""
    from quantbox.data.sync_manifest import SyncManifestError, discard_frozen_sync_snapshot

    try:
        result = discard_frozen_sync_snapshot(output_root)
    except SyncManifestError as exc:
        console.print(f"[red]冻结同步快照拒绝清理: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@data_sync_app.command("canonical-status")
def data_sync_canonical_status(
    sync_root: Path = typer.Option(
        DATA_ROOT / "sync",
        help="写入 server_canonical_status.json 的受管根目录",
    ),
    source: str = typer.Option(
        "rainyun-public-data",
        help="不含主机/IP/密钥的稳定来源标识",
    ),
):
    """生成服务器 canonical 闭合数据轻量状态文件（供页面只读，不每次重算SHA256）。"""
    from quantbox.data.public_data_status import write_server_canonical_status
    from quantbox.data.sync_manifest import SyncManifestError

    try:
        status = write_server_canonical_status(DATA_ROOT, sync_root, source=source)
    except SyncManifestError as exc:
        console.print(f"[red]canonical 状态拒绝生成: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps({
        "output": str(sync_root / "server_canonical_status.json"),
        "n_files": status["n_files"],
        "total_bytes": status["total_bytes"],
        "snapshot_sha256": status["snapshot_sha256"],
        "latest_closed_date": status["latest_closed_date"],
        "latest_crypto_utc_day": status["latest_crypto_utc_day"],
    }, ensure_ascii=False, indent=2))

@data_sync_app.command("verify-staging")
def data_sync_verify_staging(
    staging: Path = typer.Option(..., help="包含 sync_manifest.json 与相对数据路径的 staging 目录"),
):
    """只读验证 staging；缺文件、多文件、篡改、软链或路径逃逸均失败关闭。"""
    from quantbox.data.sync_manifest import (
        SYNC_MANIFEST_NAME,
        SyncManifestError,
        load_sync_manifest,
        verify_staging,
    )

    try:
        manifest = load_sync_manifest(staging / SYNC_MANIFEST_NAME)
        result = verify_staging(manifest, staging)
    except SyncManifestError as exc:
        console.print(f"[red]staging 校验失败: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))

@data_sync_app.command("prepare-staging")
def data_sync_prepare_staging(
    manifest: Path = typer.Option(..., help="已下载并通过自身 SHA 校验的 sync_manifest.json"),
    sync_root: Path = typer.Option(
        DATA_ROOT / "sync",
        help="受管 staging/snapshots/current.json 根目录",
    ),
):
    """创建/续用 staging，并从 last-good 硬链接复用相同内容。"""
    from quantbox.data.sync_manifest import SyncManifestError, prepare_staging_for_manifest

    try:
        result = prepare_staging_for_manifest(sync_root, manifest)
    except SyncManifestError as exc:
        console.print(f"[red]staging 准备失败: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))

@data_sync_app.command("import-staging")
def data_sync_import_staging(
    staging: Path = typer.Option(..., help="必须位于 sync-root/staging/ 下"),
    sync_root: Path = typer.Option(
        DATA_ROOT / "sync",
        help="不可变 snapshots 与 current.json 所在目录",
    ),
):
    """校验后原子激活 staging；失败不改变 last-good current.json。"""
    from quantbox.data.sync_manifest import SyncManifestError, import_verified_snapshot

    try:
        result = import_verified_snapshot(sync_root, staging)
    except SyncManifestError as exc:
        console.print(f"[red]同步快照拒绝导入: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@data_sync_app.command("activate")
def data_sync_activate(
    sync_root: Path = typer.Option(
        DATA_ROOT / "sync",
        help="含 snapshots/current.json 的受管同步根目录",
    ),
    data_root: Path = typer.Option(
        DATA_ROOT,
        help="PIT/events canonical 根目录；不同内容永不覆盖",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="只做全批 preflight 并输出计划，不复制文件或重建 sidecar",
    ),
    preserve_local_conflicts: bool = typer.Option(
        False,
        "--preserve-local-conflicts",
        help="保留有 closed/audited sidecar 的本机冲突版本；回执记录双方 SHA，命令降级退出",
    ),
):
    """把 active snapshot 中已验证的 A 股 PIT/events 安全投影到 canonical 路径。

    只创建缺失文件、保留同哈希文件、拒绝任何同路径内容冲突；sidecar 仅在缺失时按
    manifest 重建。该命令不读取账户、不联网、不处理 A 股日线或 Crypto 数据。
    """
    from quantbox.data.sync_manifest import (
        SyncManifestError,
        activate_active_snapshot_projection,
        plan_active_snapshot_projection,
    )

    try:
        result = (
            plan_active_snapshot_projection(sync_root, data_root)
            if dry_run
            else activate_active_snapshot_projection(
                sync_root,
                data_root,
                preserve_local_conflicts=preserve_local_conflicts,
            )
        )
    except SyncManifestError as exc:
        console.print(f"[red]canonical 投影拒绝执行: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("preserve_local_conflicts"):
        raise typer.Exit(code=2)


trading_calendar_app = typer.Typer(
    help="A 股交易日历不可变快照（refresh 联网；verify/show 只读）",
    no_args_is_help=True,
)


@trading_calendar_app.command("refresh")
def trading_calendar_refresh(
    start: str = typer.Option(..., "--start", help="起始日 YYYY-MM-DD"),
    end: str = typer.Option(..., "--end", help="结束日 YYYY-MM-DD"),
):
    """从 baostock 抓一份交易日历并按版本追加落盘（**唯一联网入口**）。

    追加式：不覆盖既有快照。gap monitor 与 A3 判定都只读快照，不调用本命令。
    """
    from quantbox.data.trading_calendar import (
        TradingCalendarError,
        refresh_calendar_snapshot,
    )

    try:
        out = refresh_calendar_snapshot(start, end)
    except TradingCalendarError as exc:
        console.print(f"[red]日历刷新失败（保留上一份已验证快照）: {exc}[/red]")
        raise typer.Exit(code=2)
    side = out["sidecar"]
    console.print(
        f"[green]新快照[/green] {out['path'].name} "
        f"覆盖 {side['coverage_start']}..{side['coverage_end']} "
        f"({side['trade_day_count']} 个交易日) source={side['source']}"
    )
    console.print(f"content_sha256={side['content_sha256']}")


@trading_calendar_app.command("verify")
def trading_calendar_verify():
    """逐份校验本地日历快照（只读，不联网）。"""
    from quantbox.data.trading_calendar import (
        list_calendar_snapshots,
        verify_calendar_snapshot,
    )

    snapshots = list_calendar_snapshots()
    if not snapshots:
        console.print("[yellow]本机没有任何交易日历快照[/yellow]")
        raise typer.Exit(code=2)
    failed = 0
    for path in snapshots:
        check = verify_calendar_snapshot(path)
        if check["valid"]:
            side = check["sidecar"]
            console.print(
                f"OK   {path.name} {side['coverage_start']}..{side['coverage_end']}"
            )
        else:
            failed += 1
            console.print(f"[red]FAIL {path.name}: {check['errors']}[/red]")
    console.print(f"校验 {len(snapshots)} 份，失败 {failed} 份")
    if failed:
        raise typer.Exit(code=2)


@trading_calendar_app.command("show")
def trading_calendar_show(
    start: str = typer.Option(..., "--start", help="起始日 YYYY-MM-DD"),
    end: str = typer.Option(..., "--end", help="结束日 YYYY-MM-DD"),
):
    """按只读路径取出区间内的交易日；无覆盖即 fail-closed（不推算）。"""
    from quantbox.data.trading_calendar import TradingCalendarError, load_trading_days

    try:
        out = load_trading_days(start, end)
    except TradingCalendarError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    console.print(json.dumps({
        "snapshot": out["snapshot_name"],
        "required_start": out["required_start"],
        "required_end": out["required_end"],
        "trade_day_count": len(out["trade_dates"]),
        "trade_dates": out["trade_dates"],
        "rejected_snapshots": out["rejected_snapshots"],
    }, ensure_ascii=False, indent=2))


@trading_calendar_app.command("gap-check")
def trading_calendar_gap_check(
    start: str = typer.Option(None, "--start", help="起始日；默认 A3 正式监控起点"),
    end: str = typer.Option(None, "--end", help="结束日；默认检查当日"),
    no_cross_check: bool = typer.Option(
        False, "--no-cross-check", help="跳过指数日历交叉校验（离线时用）",
    ),
    allow_replay_ledger: bool = typer.Option(
        False, "--allow-replay-ledger",
        help="正式月份允许非 authoritative 台账（仅本机查看用，不用于验收）",
    ),
):
    """交易日 accepted 缺口检查：只读，落不可变报告，退出码 0/2。

    判据是严格回放自己的四条 sidecar 校验，不是文件存在性；分母来自被钉住的
    交易日历快照，不是指数日线。
    """
    from quantbox.production.corpus_gap_monitor import (
        CorpusGapMonitorError,
        check_corpus_gaps,
        write_gap_report,
    )

    provider = None
    if no_cross_check:
        def provider(_s, _e):
            return {"status": "cross_check_unavailable", "reason": "disabled_by_flag"}

    try:
        report = check_corpus_gaps(
            start=start, end=end, index_days_provider=provider,
            allow_replay_ledger=allow_replay_ledger,
        )
        path = write_gap_report(report)
    except CorpusGapMonitorError as exc:
        console.print(f"[red]缺口检查无法进行（必要输入不可用）: {exc}[/red]")
        raise typer.Exit(code=2)

    cross = report["cross_check"]
    console.print(
        f"[bold]{report['window']['start']}..{report['window']['end']}[/bold] "
        f"交易日 {report['expected_count']} 个，其中已到期 {report['due_count']} 个"
    )
    console.print(
        f"accepted={len(report['accepted_dates'])} "
        f"pending_recovery={len(report['pending_recovery_dates'])} "
        f"future={len(report['future_dates'])} "
        f"overdue_gap={len(report['overdue_gap_dates'])} "
        f"rejected={len(report['rejected_dates'])}"
    )
    if report["overdue_gap_dates"]:
        console.print(f"[red]逾期缺口: {report['overdue_gap_dates']}[/red]")
    for row in report["per_date"]:
        if row["status"] == "rejected":
            console.print(f"[red]拒绝 {row['date']}: {row['reasons']}[/red]")
    authority = report["corpus_authority"]
    if authority["checked"] and not authority["valid"]:
        console.print(
            f"[red]权威台账不可用: role={authority['role']} "
            f"{authority['errors']}[/red]"
        )
    if cross["status"] != "ok":
        console.print(f"[yellow]交叉校验不可用: {cross['reason']}（不等于日历冲突）[/yellow]")
    elif cross["conflicts"]:
        console.print(f"[red]日历冲突（不自动择一）: {cross['conflicts']}[/red]")
    console.print(f"日历快照: {report['calendar']['snapshot']}")
    console.print(f"报告: {path}")
    if report["exit_code"]:
        console.print(f"[red]verdict={report['verdict']} blockers={report['blockers']}[/red]")
        raise typer.Exit(code=2)
    console.print("[green]verdict=clean[/green]")


corpus_ledger_app = typer.Typer(
    help="A 股严格语料 append-only 权威台账（离线只读输入；只增不改）",
    no_args_is_help=True,
)


@corpus_ledger_app.command("init")
def corpus_ledger_init(
    role: str = typer.Option(
        ..., "--role",
        help="authoritative（服务器权威轨，可进 A3）或 replay_only（本机回放制品）",
    ),
    note: str = typer.Option("", "--note", help="备注，进入契约"),
):
    """为本条 ledger 冻结身份契约（authority contract）。

    authority_id 只是一个可以照抄的字符串，本机制品里写的也是同一个值。契约绑定
    **这一条** ledger 的 genesis entry SHA 与显式 role，A3 校验的是契约 SHA 与
    genesis，不是那个字符串。
    """
    from quantbox.production.corpus_ledger import (
        CorpusLedgerError,
        create_authority_contract,
    )

    try:
        out = create_authority_contract(role, note=note or None)
    except CorpusLedgerError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    contract = out["contract"]
    state = "已存在（幂等）" if out["idempotent"] else "已创建"
    console.print(
        f"[green]{state}[/green] role={contract['authoritative_corpus_role']} "
        f"genesis={contract['genesis_entry_sha256'][:16]} "
        f"contract_sha={contract['contract_sha256'][:16]} "
        f"可进正式门={contract['eligible_for_formal_gate']}"
    )


@corpus_ledger_app.command("freeze-month")
def corpus_ledger_freeze_month(
    month: str = typer.Argument(..., help="YYYY-MM，例如 2026-08"),
):
    """冻结某个月的交易日分母（A3 用 ledger 里的冻结值，不重读最新日历）。"""
    from quantbox.production.corpus_ledger import (
        CorpusLedgerError,
        freeze_month_denominator,
    )

    try:
        out = freeze_month_denominator(month)
    except CorpusLedgerError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    entry = out["entry"]
    state = "已存在（幂等）" if out["idempotent"] else "已冻结"
    console.print(
        f"[green]{state}[/green] {month} 交易日 {entry['trade_date_count']} 个 "
        f"list_sha={entry['trade_dates_sha256'][:16]} "
        f"calendar={entry['calendar_snapshot']}"
    )


@corpus_ledger_app.command("amend-month")
def corpus_ledger_amend_month(
    month: str = typer.Argument(..., help="YYYY-MM"),
    reason: str = typer.Option(..., "--reason", help="修订理由（必填，会进哈希链）"),
):
    """显式修订已冻结月份的分母；原条目永久保留，不重写旧链。"""
    from quantbox.production.corpus_ledger import (
        CorpusLedgerError,
        amend_month_denominator,
    )

    try:
        out = amend_month_denominator(month, reason)
    except CorpusLedgerError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    if out["idempotent"]:
        console.print(f"[yellow]{month} 与冻结值一致，无需修订[/yellow]")
        return
    console.print(
        f"[green]已追加修订[/green] {month} -> "
        f"{out['entry']['trade_date_count']} 个交易日"
    )


@corpus_ledger_app.command("reconcile")
def corpus_ledger_reconcile(
    start: str = typer.Option(..., "--start", help="起始日 YYYY-MM-DD"),
    end: str = typer.Option(..., "--end", help="结束日 YYYY-MM-DD"),
    cross_check_report: Path = typer.Option(
        None, "--cross-check-report",
        help="gap-check 产出的报告；不给则记 degraded（本命令本身不联网）",
    ),
):
    """幂等对账：把区间内所有已到期且 accepted 的交易日补登进台账。"""
    from quantbox.production.corpus_ledger import CorpusLedgerError, reconcile

    cross = None
    if cross_check_report is not None:
        try:
            cross = json.loads(cross_check_report.read_text(encoding="utf-8")).get(
                "cross_check",
            )
        except (OSError, json.JSONDecodeError) as exc:
            console.print(f"[red]交叉校验报告不可读: {exc}[/red]")
            raise typer.Exit(code=2)
    try:
        out = reconcile(start=start, end=end, cross_check=cross)
    except CorpusLedgerError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)

    console.print(
        f"[bold]{start}..{end}[/bold] 交易日 {out['expected_trading_days']} 个；"
        f"新登记 {len(out['appended'])}，幂等跳过 {len(out['skipped_idempotent'])}，"
        f"未到期 {len(out['not_yet_due'])}，未接受 {len(out['not_accepted'])}"
    )
    if out["appended"]:
        console.print(f"新登记: {out['appended']}")
    for row in out["blocked"]:
        console.print(f"[red]阻止入账 {row['date']}: {row['reason']}[/red]")
    for row in out["frozen_month_divergence"]:
        console.print(
            f"[red]冻结分母偏离 {row['month']}: "
            f"{row['frozen_count']} -> {row['current_count']} 个交易日；"
            f"需显式 amend-month，不会静默重读[/red]"
        )
    console.print(
        f"交叉校验: {out['cross_check_status']}；"
        f"链长 {out['chain']['length']}，已登记 {out['registered_total']} 天"
    )
    if out["exit_code"]:
        console.print(f"[red]blockers={out['blockers']}[/red]")
        raise typer.Exit(code=2)
    console.print("[green]台账对账通过[/green]")


@corpus_ledger_app.command("verify")
def corpus_ledger_verify(
    require_authoritative: bool = typer.Option(
        False, "--require-authoritative",
        help="要求 role=authoritative（A3 路径用；默认只报告角色）",
    ),
):
    """重算整条哈希链、校验身份契约并汇总台账内容（只读）。"""
    from quantbox.production.corpus_ledger import (
        ENTRY_ACCEPTED_DAY,
        ROLE_AUTHORITATIVE,
        CorpusLedgerError,
        default_ledger_path,
        read_ledger,
        verify_authority,
        verify_chain,
    )

    path = default_ledger_path()
    try:
        entries = read_ledger(path)
    except CorpusLedgerError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2)
    if not entries:
        console.print("[yellow]本机尚无语料台账[/yellow]")
        raise typer.Exit(code=2)
    chain = verify_chain(entries)
    days = [e["market_date"] for e in entries if e.get("kind") == ENTRY_ACCEPTED_DAY]
    console.print(f"台账: {path}")
    console.print(
        f"链长 {chain['length']}，已登记交易日 {len(days)}，"
        f"tail={chain['tail_sha256'][:16]}"
    )
    failed = not chain["valid"]
    if failed:
        console.print(f"[red]链校验失败: {chain['errors']}[/red]")
    try:
        authority = verify_authority(
            path, require_role=ROLE_AUTHORITATIVE if require_authoritative else None,
        )
        console.print(
            f"身份: role={authority['role']} "
            f"contract_sha={(authority['contract_sha256'] or '')[:16]} "
            f"genesis={(authority['genesis_entry_sha256'] or '')[:16]}"
        )
        if not authority["valid"]:
            failed = True
            console.print(f"[red]身份契约校验失败: {authority['errors']}[/red]")
    except CorpusLedgerError as exc:
        failed = failed or require_authoritative
        console.print(f"[yellow]{exc}[/yellow]")
    if failed:
        raise typer.Exit(code=2)
    console.print("[green]哈希链与身份契约均通过[/green]")


@corpus_ledger_app.command("maintenance")
def corpus_ledger_maintenance():
    """每日维护链：先 reconcile 再 gap-check（单进程顺序执行，服务器 timer 入口）。

    2026-08-01 之前**不调用 reconcile**（台账必须保持字节不变，直到有人显式
    `init --role ...` 定下身份），只走 gap-check 的 not_started 路径。
    reconcile 报业务 blocker 或 fail-closed 时，仍然继续生成当天的 gap report。
    """
    from quantbox.production.corpus_maintenance import run_maintenance

    out = run_maintenance()
    console.print(
        f"[bold]corpus maintenance[/bold] today={out['today']} "
        f"formal_start={out['formal_monitor_start']}"
    )
    for step in out["steps"]:
        colour = "green" if step["status"] == "ok" else (
            "yellow" if step["status"] == "skipped" else "red"
        )
        extra = step.get("reason") or step.get("verdict") or ""
        console.print(
            f"[{colour}]{step['step']}: {step['status']}[/{colour}] "
            f"exit={step['exit_code']} {extra}"
        )
        if step.get("error"):
            console.print(f"[red]  {step['error']}[/red]")
        if step.get("appended"):
            console.print(f"  新登记: {step['appended']}")
        if step.get("blockers"):
            console.print(f"[red]  blockers={step['blockers']}[/red]")
        if step.get("report_path"):
            console.print(f"  报告: {step['report_path']}")
    if out["exit_code"]:
        raise typer.Exit(code=out["exit_code"])
