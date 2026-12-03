"""M1 纸面前向测试 CLI（protocols/paper_m1_v1.json）：零风险、每次读取都记账。

- `status`：协议、纸面账本、数据覆盖（只读；只显示账本里已记录的数字，不计算任何收益）。
- `update-data`：首次复制研究语料的 29 个 OKX 目录，然后只追加公开数据（OKX 已收盘 1h K 线与
  已结算资金费、Binance Vision 日度 metrics 归档，逐个核对官方 CHECKSUM），再重建前向 metrics
  面板。不下单、不需要 API key、不访问账户。
- `read`：不带 `--confirm` 只报告这次读取会覆盖到哪里（零写入、不算绩效）；带 `--confirm`
  才读：先在纸面账本写 read_open，再建越过 HISTORY_END 的连接并结算已平仓的纸面交易。
  中途任何失败都记 read_failure，这次读取照样算数。终读（数据覆盖整个成员窗口）时
  写下唯一一次判决；此前的读数只供展示，不下结论、不提前停、不延长。
- `cycle`：服务器定时任务（quantbox-paper-trading.timer）用：update-data，然后只在数据
  推进时做一次 `read --confirm`；种子未导入时什么都不做（红色退出），从不自己播种。
- `export-seed` / `import-seed`：2026-10 把唯一写者从本机换到服务器的一次性交接
  （见 `quantbox/research/v2_paper_seed.py`）；交接后本机拒绝 `update-data`、
  `read --confirm` 与 `cycle`。

M1 的正式判决、全局试验账本与验证通道都不受影响。
"""
from __future__ import annotations

import json
import sys

import typer

v2_paper_app = typer.Typer(
    help="M1 纸面前向测试（paper_m1_v1）：零风险模拟交易（服务器定时跑）；每次读取先记账",
    no_args_is_help=True,
)


def _emit(doc: object) -> None:
    sys.stdout.write(json.dumps(doc, ensure_ascii=False, indent=2, default=str) + "\n")


def _fail(message: str, code: int = 2) -> None:
    print(message, file=sys.stderr)
    raise typer.Exit(code=code)


def _refuse_if_handed_over(what: str) -> None:
    """账本交给服务器之后，本机不得再写它（或它的语料）：两份哈希链会分叉。"""
    from quantbox.research import v2_paper_m1 as paper
    from quantbox.research.v2_paper_seed import marker_path, read_marker

    marker = read_marker(paper.DEFAULT_LEDGER_PATH)
    if marker is not None:
        _fail(
            f"{what} 被拒绝：这份纸面账本已于 {marker.get('migrated_at', '?')} 交给服务器"
            f"（{marker_path(paper.DEFAULT_LEDGER_PATH)}），服务器是唯一写者。"
            "看结果请打开面板「模拟交易」页；只有放弃迁移时才删除该标记文件。"
        )


@v2_paper_app.command("status")
def status_cmd() -> None:
    """协议 + 纸面账本 + 数据覆盖（只读）。退出码 0 = 账本哈希链完好。"""
    from quantbox.research.v2_paper_m1 import PaperTestError, paper_status

    try:
        report = paper_status()
    except PaperTestError as exc:
        _fail(f"纸面账本或协议校验失败: {exc}")
    _emit(report)


@v2_paper_app.command("update-data")
def update_data_cmd(
    skip_okx: bool = typer.Option(False, "--skip-okx", help="不追加 OKX K 线与资金费"),
    skip_binance: bool = typer.Option(False, "--skip-binance", help="不下载 Binance Vision 归档"),
) -> None:
    """复制种子（仅首次）+ 只追加公开数据 + 重建前向 metrics 面板。退出码 0 = 全部就绪。"""
    from quantbox.research.v2_paper_data import PaperDataError, update_paper_data

    _refuse_if_handed_over("v2-paper update-data")
    try:
        report = update_paper_data(skip_okx=skip_okx, skip_binance=skip_binance)
    except PaperDataError as exc:
        _fail(f"纸面语料更新失败: {exc}")
    okx = report["okx"]
    binance = report["binance"]
    coverage = report["coverage"]
    _emit({
        "ok": report["ok"],
        "seed": report["seed"],
        "okx": {k: okx.get(k) for k in (
            "skipped", "ok", "checked_at", "appended_bars", "appended_funding",
            "errors", "funding_blocked")},
        "binance": {k: binance.get(k) for k in (
            "skipped", "ok", "last_day_requested", "downloaded", "n_errors", "errors", "panel_end")},
        "panel": report["panel"],
        "coverage": {k: coverage.get(k) for k in (
            "as_of", "metrics_panel_end", "min_horizon", "max_horizon", "problems")},
    })
    if not report["ok"]:
        raise typer.Exit(code=2)


@v2_paper_app.command("read")
def read_cmd(
    confirm: bool = typer.Option(
        False, "--confirm", help="真的读取并记账（先写 read_open）；不带则只报告覆盖范围"),
) -> None:
    """一次纸面读取。不带 --confirm 零写入；带了则每次都进纸面账本。"""
    from quantbox.research.v2_paper_data import PaperDataError
    from quantbox.research.v2_paper_m1 import PaperTestError, run_paper_read

    if confirm:
        _refuse_if_handed_over("v2-paper read --confirm")
    try:
        out = run_paper_read(confirm=confirm)
    except (PaperTestError, PaperDataError) as exc:
        _fail(f"纸面读取被拒绝或失败: {exc}")
    _emit(out)
    if not confirm and out.get("problems"):
        raise typer.Exit(code=2)


@v2_paper_app.command("cycle")
def cycle_cmd() -> None:
    """服务器定时任务：追加公开数据；数据推进了才做一次记账读取。

    退出码 0 = 正常（读了一次，或没有新数据可读，或测试已判决结束）；
    2 = 种子未导入、数据更新或读取被拒绝/失败（定时任务保持红色，下一次自动重试）。
    终读不是单独的动作：数据第一次覆盖整个成员窗口时，这次读取按协议就是终读，
    唯一的判决随之写进账本，之后的 cycle 只报告"测试已结束"。
    它从不自己播种：协议的种子是 2026-09-28 从研究语料复制的那一份，服务器上只能经
    `import-seed` 得到；就地播种会复制服务器上更新的研究语料，等于换掉种子。
    """
    from pathlib import Path

    from quantbox.research import v2_paper_data as paper_data
    from quantbox.research import v2_paper_m1 as paper

    _refuse_if_handed_over("v2-paper cycle")
    corpus = Path(paper_data.DEFAULT_PAPER_ROOT) / paper_data.CORPUS_FILE
    ledger = Path(paper.DEFAULT_LEDGER_PATH)
    if not corpus.is_file() or not ledger.is_file():
        _emit({
            "cycle": "not_seeded",
            "corpus": str(corpus), "corpus_present": corpus.is_file(),
            "ledger": str(ledger), "ledger_present": ledger.is_file(),
            "hint": "先用 v2-paper import-seed 导入本机交来的种子；cycle 不会自己播种",
        })
        raise typer.Exit(code=2)
    try:
        status = paper.paper_status()
    except paper.PaperTestError as exc:
        _fail(f"纸面账本或协议校验失败: {exc}")
    if status.get("verdict") is not None:
        _emit({"cycle": "test_complete", "verdict": status["verdict"]})
        return
    try:
        report = paper_data.update_paper_data()
    except paper_data.PaperDataError as exc:
        _fail(f"纸面语料更新失败: {exc}")
    coverage = report.get("coverage") or {}
    update_summary = {
        "ok": report.get("ok"),
        "okx_errors": (report.get("okx") or {}).get("errors"),
        "funding_blocked": (report.get("okx") or {}).get("funding_blocked"),
        "binance_errors": (report.get("binance") or {}).get("errors"),
        "panel": report.get("panel"),
        "as_of": coverage.get("as_of"),
        "problems": coverage.get("problems"),
    }
    if not report.get("ok"):
        _emit({"cycle": "update_failed", "update": update_summary})
        raise typer.Exit(code=2)
    try:
        plan = paper.run_paper_read(confirm=False)
    except (paper.PaperTestError, paper_data.PaperDataError) as exc:
        _fail(f"纸面读取预检失败: {exc}")
    if plan.get("problems"):
        _emit({"cycle": "read_refused", "problems": plan["problems"], "update": update_summary})
        raise typer.Exit(code=2)
    last = status.get("last_result") or {}
    if last.get("as_of") == plan.get("as_of") and not plan.get("final_read"):
        _emit({"cycle": "no_new_data", "as_of": plan.get("as_of"),
               "last_read_index": last.get("read_index")})
        return
    try:
        out = paper.run_paper_read(confirm=True)
    except (paper.PaperTestError, paper_data.PaperDataError) as exc:
        _fail(f"纸面读取失败（已记 read_failure）: {exc}")
    _emit({"cycle": "read", "read_index": out.get("read_index"), "as_of": out.get("as_of"),
           "final_read": out.get("final_read"), "headline": out.get("headline"),
           "verdict": out.get("verdict")})


@v2_paper_app.command("export-seed")
def export_seed_cmd(
    out_dir: str = typer.Option(
        "data/backups/paper_seed", "--out-dir", help="压缩包输出目录（相对仓库根，或绝对路径）"),
) -> None:
    """把纸面语料、冻结 v1 输入、纸面账本与读数制品打包交给服务器（一次性）。

    打包成功后在本机账本旁写交接标记：此后本机拒绝 `update-data`、`read --confirm` 与 `cycle`。
    """
    from pathlib import Path

    from quantbox.paths import ROOT
    from quantbox.research.v2_paper_m1 import PaperTestError
    from quantbox.research.v2_paper_seed import PaperSeedError, export_seed

    target = Path(out_dir)
    if not target.is_absolute():
        target = ROOT / target
    try:
        report = export_seed(out_dir=target)
    except (PaperSeedError, PaperTestError, OSError) as exc:
        _fail(f"导出被拒绝: {exc}")
    _emit(report)


@v2_paper_app.command("import-seed")
def import_seed_cmd(
    archive: str = typer.Argument(..., help="export-seed 生成的 quantbox-paper-seed-*.tar.gz"),
    sha256: str = typer.Option(..., "--sha256", help="导出时报告的 archive_sha256"),
) -> None:
    """服务器上以 quantbox 用户运行：校验后把种子放进 data/ 与 reports/（不覆盖任何不同的文件）。"""
    from quantbox.research.v2_paper_m1 import PaperTestError
    from quantbox.research.v2_paper_seed import PaperSeedError, import_seed

    try:
        report = import_seed(archive, expected_sha256=sha256)
    except (PaperSeedError, PaperTestError, OSError, ValueError) as exc:
        _fail(f"导入被拒绝: {exc}")
    _emit(report)
