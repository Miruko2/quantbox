"""CLI 命令面快照。

`cli.py` 曾达 3400+ 行 / 66 个命令，正在按域逐步拆到 `cli_crypto_radar.py` /
`cli_qeval.py` 等模块。拆分的唯一硬要求是**命令面一个字都不许变**：命令名、子命令名
都是用户与文档（含 AI_HANDOFF_NEXT.md 里的固定命令）依赖的接口。

`test_handoff_commands.py` 只覆盖交接文档里出现过的调用；没被文档提到的命令若在搬迁中
掉了，没有任何东西会发现。所以这里对整个命令面做快照。

新增命令是正常演进：把名字加进下面的集合即可。**删除或改名**必须是显式决定，
而不是某次重构的副作用。
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from quantbox.cli import app

# ---- 顶层命令与命令组（41 项，2026-07-27 拆出 qeval 后实测） ----
EXPECTED_TOP_LEVEL = {
    # 数据
    "update", "update-pool", "refresh-industry", "events", "news",
    "backfill-events", "backfill-delisted", "snapshot-pit", "snapshot-events",
    # 研究
    "backtest", "screen", "screen-backtest", "optimize", "event-study",
    "ml-train", "run-protocol", "adjudicate", "retirement-status",
    "strict-evidence-verify", "event-semantics", "exploratory-findings",
    # A 股生产观察
    "ashare-observe", "ashare-observe-daily", "track-outcomes", "track-record",
    # 运维 / 面板
    "dashboard", "ai-review", "data-contract-check",
    # 交易（paper / live / demo）
    "paper", "live",
    "perp-demo", "perp-demo-status", "perp-demo-close", "perp-demo-supervise",
    "perp-demo-ws-check", "perp-demo-fix-stops",
    # 命令组
    "crypto-radar", "qeval", "perp-data", "data-archive", "data-sync",
    "trading-calendar", "corpus-ledger",
    "hypothesis",
    # v2 研究程序（2026-08-15 层①想法矿；2026-08-16 ⑤批次编排器；2026-09-28 验证通道、
    # M1 纸面前向测试；2026-12-01 A股ETF前向纸面追踪）
    "v2-miner", "v2-batch", "v2-validation", "v2-paper", "etf-paper",
}

# ---- 命令组的子命令（6 组全覆盖，2026-07-27 实测） ----
EXPECTED_GROUPS = {
    "qeval": {
        "run", "holdout", "list", "compare", "champion", "smoke",
        "fingerprint", "regimes", "index-rebalance", "etf-rotation",
    },
    "data-archive": {"create", "verify", "list", "pull-server"},
    "trading-calendar": {"refresh", "verify", "show", "gap-check"},
    "corpus-ledger": {
        "init", "freeze-month", "amend-month", "reconcile", "verify",
        "maintenance",
    },
    "data-sync": {
        "activate", "canonical-status", "discard-freeze", "freeze",
        "import-staging", "manifest",
        "prepare-staging", "verify-staging",
    },
    "hypothesis": {"list", "show", "family-status"},
    "perp-data": {
        "update", "audit", "import-funding", "fetch-funding-cdn",
        "import-funding-cdn", "register-funding-gap", "salvage-gap-right-edge", "fingerprint",
        "exec-update", "exec-watch", "exec-audit",
        "oi-update",
        "rubik-stats-update",
        "gap-recheck",
        "binance-import",
        "binance-metrics-audit",
        "market-brief",
        "liquidation-update",
        "binance-liq-watch",
        "binance-liq-audit",
        "okx-micro-watch",
        "okx-micro-audit",
        "taker-admission",
        "taker-shadow-status",
        "taker-cost-surface",
    },
    "crypto-radar": {
        "run", "track", "forward-progress", "replay", "replay-ablation",
        "replay-analysis", "replay-consistency", "replay-drawdown",
        "replay-features", "replay-filter", "replay-full-report",
        "replay-horizon", "replay-overlap", "replay-report",
        "replay-summary", "replay-trend", "replay-v2-brief",
    },
    "v2-miner": {"run-batch"},
    "v2-batch": {"register", "reconcile", "status", "judge"},
    "v2-validation": {"status", "horizon", "freeze", "run", "calibrate", "effective-n", "looks"},
    # 2026-10-22：cycle（服务器定时任务）、export-seed / import-seed（唯一写者交接）
    "v2-paper": {"status", "update-data", "read", "cycle", "export-seed", "import-seed"},
    # 2026-12-01：A 股跨资产场内 ETF 前向纸面追踪
    "etf-paper": {"init", "status", "update-data", "plan", "cycle"},
}


def _root():
    return get_command(app)


def _names(cmd) -> set[str]:
    return set(getattr(cmd, "commands", {}).keys())


def test_cli_import_does_not_eagerly_import_ccxt():
    """Slim public-data health commands must start inside the server timeout."""
    probe = (
        "import sys; import quantbox.cli; "
        "assert not any(n == 'ccxt' or n.startswith('ccxt.') for n in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


class TestTopLevelSurface:
    def test_no_command_disappeared(self):
        got = _names(_root())
        missing = EXPECTED_TOP_LEVEL - got
        assert not missing, (
            f"命令消失了（很可能是某次按域拆分的副作用）: {sorted(missing)}"
        )

    def test_new_commands_are_declared_here(self):
        """新增命令要显式登记，保证这份快照不腐烂。"""
        got = _names(_root())
        extra = got - EXPECTED_TOP_LEVEL
        assert not extra, (
            f"新增了命令但没登记进快照: {sorted(extra)}。"
            "确认是有意新增后，把名字加进 EXPECTED_TOP_LEVEL。"
        )

    def test_every_group_is_a_group(self):
        root = _root()
        for name in EXPECTED_GROUPS:
            assert hasattr(root.commands[name], "commands"), f"{name} 不再是命令组"


class TestGroupSurface:
    @pytest.mark.parametrize("group", sorted(EXPECTED_GROUPS))
    def test_group_subcommands_intact(self, group):
        got = _names(_root().commands[group])
        assert got == EXPECTED_GROUPS[group], (
            f"{group} 子命令面变了: 缺 {sorted(EXPECTED_GROUPS[group] - got)}, "
            f"多 {sorted(got - EXPECTED_GROUPS[group])}"
        )


class TestDataSyncActivateExitCodes:
    def test_dry_run_with_preserved_conflicts_is_degraded_exit_two(self, monkeypatch):
        from quantbox.data import sync_manifest

        monkeypatch.setattr(
            sync_manifest,
            "plan_active_snapshot_projection",
            lambda *_args, **_kwargs: {
                "snapshot_sha256": "a" * 64,
                "preserve_local_conflicts": 2,
                "files": [],
            },
        )
        result = CliRunner().invoke(app, ["data-sync", "activate", "--dry-run"])
        assert result.exit_code == 2
        assert '"preserve_local_conflicts": 2' in result.stdout


class TestTakerAdmissionCli:
    def test_shadow_admit_is_read_only_by_default(self, tmp_path, monkeypatch):
        from quantbox.market import crypto_taker_admission

        candidate = tmp_path / "candidate.json"
        candidate.write_text("{}", encoding="utf-8")
        monkeypatch.setattr(
            crypto_taker_admission,
            "load_taker_candidate",
            lambda path: {"candidate_id": path.stem},
        )
        monkeypatch.setattr(
            crypto_taker_admission,
            "evaluate_taker_admission",
            lambda *_args, **_kwargs: {"decision": "shadow_admit"},
        )

        result = CliRunner().invoke(
            app,
            ["perp-data", "taker-admission", "--candidate", str(candidate)],
        )

        assert result.exit_code == 0
        assert '"order_entry": false' in result.stdout
        assert '"maker_allowed": false' in result.stdout
        assert '"artifact": null' in result.stdout

    def test_reject_is_fail_closed_exit_two(self, tmp_path, monkeypatch):
        from quantbox.market import crypto_taker_admission

        candidate = tmp_path / "candidate.json"
        candidate.write_text("{}", encoding="utf-8")
        monkeypatch.setattr(
            crypto_taker_admission,
            "load_taker_candidate",
            lambda _path: {"candidate_id": "rejected"},
        )
        monkeypatch.setattr(
            crypto_taker_admission,
            "evaluate_taker_admission",
            lambda *_args, **_kwargs: {"decision": "reject"},
        )

        result = CliRunner().invoke(
            app,
            ["perp-data", "taker-admission", "--candidate", str(candidate)],
        )

        assert result.exit_code == 2
        assert '"decision": "reject"' in result.stdout

    def test_artifact_write_requires_explicit_switch(self, tmp_path, monkeypatch):
        from quantbox.market import crypto_taker_admission

        candidate = tmp_path / "candidate.json"
        candidate.write_text("{}", encoding="utf-8")
        expected = tmp_path / "reports" / "admission.json"
        calls = []
        monkeypatch.setattr(
            crypto_taker_admission,
            "load_taker_candidate",
            lambda _path: {"candidate_id": "admitted"},
        )
        monkeypatch.setattr(
            crypto_taker_admission,
            "evaluate_taker_admission",
            lambda *_args, **_kwargs: {"decision": "shadow_admit"},
        )
        monkeypatch.setattr(
            crypto_taker_admission,
            "write_taker_admission_artifact",
            lambda *_args, **kwargs: calls.append(kwargs["reports_root"]) or expected,
        )

        result = CliRunner().invoke(
            app,
            [
                "perp-data", "taker-admission",
                "--candidate", str(candidate),
                "--write-artifact",
                "--reports-root", str(tmp_path / "reports"),
            ],
        )

        assert result.exit_code == 0
        assert calls == [tmp_path / "reports"]
        assert json.loads(result.stdout)["artifact"] == str(expected)


class TestTakerShadowStatusCli:
    def test_ready_status_uses_index_and_never_exposes_demo_or_orders(
        self, tmp_path, monkeypatch
    ):
        from quantbox.market import crypto_taker_shadow

        calls = []
        monkeypatch.setattr(
            crypto_taker_shadow,
            "build_taker_shadow_status",
            lambda **kwargs: calls.append(kwargs) or {
                "conclusion": {"execution_data_ready": True},
                "execution_evidence": {"daily": [{"large": "detail"}]},
            },
        )
        result = CliRunner().invoke(
            app,
            [
                "perp-data", "taker-shadow-status",
                "--data-root", str(tmp_path / "data"),
                "--reports-root", str(tmp_path / "reports"),
                "--summary-only",
            ],
        )

        assert result.exit_code == 0
        assert calls[0]["use_derived_index"] is True
        body = json.loads(result.stdout)
        assert body["demo_account_access"] is False
        assert body["order_entry"] is False
        assert body["maker_allowed"] is False
        assert body["artifact"] is None
        assert "daily" not in body["status"]["execution_evidence"]

    def test_immature_status_is_exit_two_and_full_audit_bypasses_index(
        self, tmp_path, monkeypatch
    ):
        from quantbox.market import crypto_taker_shadow

        calls = []
        monkeypatch.setattr(
            crypto_taker_shadow,
            "build_taker_shadow_status",
            lambda **kwargs: calls.append(kwargs) or {
                "conclusion": {"execution_data_ready": False},
            },
        )
        result = CliRunner().invoke(
            app,
            [
                "perp-data", "taker-shadow-status",
                "--data-root", str(tmp_path / "data"),
                "--reports-root", str(tmp_path / "reports"),
                "--full-audit",
            ],
        )

        assert result.exit_code == 2
        assert calls[0]["use_derived_index"] is False

    def test_status_artifact_write_requires_explicit_switch(self, tmp_path, monkeypatch):
        from quantbox.market import crypto_taker_shadow

        expected = tmp_path / "reports" / "status.json"
        writes = []
        monkeypatch.setattr(
            crypto_taker_shadow,
            "build_taker_shadow_status",
            lambda **_kwargs: {"conclusion": {"execution_data_ready": True}},
        )
        monkeypatch.setattr(
            crypto_taker_shadow,
            "write_taker_shadow_status",
            lambda *_args, **kwargs: writes.append(kwargs["reports_root"]) or expected,
        )
        result = CliRunner().invoke(
            app,
            [
                "perp-data", "taker-shadow-status",
                "--data-root", str(tmp_path / "data"),
                "--reports-root", str(tmp_path / "reports"),
                "--write-artifact",
            ],
        )

        assert result.exit_code == 0
        assert writes == [tmp_path / "reports"]
        assert json.loads(result.stdout)["artifact"] == str(expected)


class TestTakerCostSurfaceCli:
    def test_diagnostic_surface_never_claims_promotion(self, tmp_path, monkeypatch):
        from quantbox.market import crypto_taker_cost_surface

        monkeypatch.setattr(
            crypto_taker_cost_surface,
            "build_taker_cost_surface",
            lambda **_kwargs: {
                "schema_version": 1,
                "kind": "crypto_taker_cost_surface_v1",
                "data_root": str(tmp_path / "data"),
                "maturity": {"eligible_for_promotion": False},
                "instruments": [{"status": "ok", "notionals": []}],
            },
        )
        result = CliRunner().invoke(
            app,
            [
                "perp-data", "taker-cost-surface",
                "--data-root", str(tmp_path / "data"),
                "--summary-only",
            ],
        )
        assert result.exit_code == 0
        body = json.loads(result.stdout)
        assert body["observation_only"] is True
        assert body["order_entry"] is False
        assert body["maker_allowed"] is False
        assert body["eligible_for_promotion"] is False
        assert body["artifact"] is None

    def test_no_usable_instrument_is_exit_two(self, tmp_path, monkeypatch):
        from quantbox.market import crypto_taker_cost_surface

        monkeypatch.setattr(
            crypto_taker_cost_surface,
            "build_taker_cost_surface",
            lambda **_kwargs: {
                "data_root": str(tmp_path / "data"),
                "instruments": [{
                    "status": "microstructure_unavailable",
                    "detail": "missing microstructure folder for BTC-USDT-SWAP",
                    "expected_path": str(tmp_path / "data" / "crypto_perp"),
                }],
            },
        )
        result = CliRunner().invoke(
            app,
            [
                "perp-data", "taker-cost-surface",
                "--data-root", str(tmp_path / "data"),
                "--summary-only",
            ],
        )
        assert result.exit_code == 2
        body = json.loads(result.stdout)
        assert "missing microstructure folder" in body["surface"]["instruments"][0]["detail"]

    def test_artifact_write_requires_explicit_switch(self, tmp_path, monkeypatch):
        from quantbox.market import crypto_taker_cost_surface

        expected = tmp_path / "reports" / "surface.json"
        writes = []
        monkeypatch.setattr(
            crypto_taker_cost_surface,
            "build_taker_cost_surface",
            lambda **_kwargs: {"instruments": [{"status": "ok"}]},
        )
        monkeypatch.setattr(
            crypto_taker_cost_surface,
            "write_taker_cost_surface",
            lambda *_args, **kwargs: writes.append(kwargs["reports_root"]) or expected,
        )
        result = CliRunner().invoke(
            app,
            [
                "perp-data", "taker-cost-surface",
                "--data-root", str(tmp_path / "data"),
                "--reports-root", str(tmp_path / "reports"),
                "--write-artifact",
            ],
        )
        assert result.exit_code == 0
        assert writes == [tmp_path / "reports"]
        assert json.loads(result.stdout)["artifact"] == str(expected)


class TestSplitModulesOwnTheirSubApps:
    """拆出去的模块必须自带 Typer 子应用，且不反向导入 cli（否则循环导入）。"""

    @pytest.mark.parametrize(
        "module,attr",
        [
            ("quantbox.cli_crypto_radar", "crypto_radar_app"),
            ("quantbox.cli_qeval", "qeval_app"),
            ("quantbox.cli_data_ops", "data_sync_app"),
            ("quantbox.cli_data_ops", "data_archive_app"),
            ("quantbox.cli_data_ops", "hypothesis_app"),
            ("quantbox.cli_perp_data", "perp_data_app"),
        ],
    )
    def test_module_exposes_its_sub_app(self, module, attr):
        import importlib

        mod = importlib.import_module(module)
        assert hasattr(mod, attr)

    @pytest.mark.parametrize(
        "module",
        [
            "quantbox.cli_crypto_radar",
            "quantbox.cli_qeval",
            "quantbox.cli_data_ops",
            "quantbox.cli_perp_data",
            "quantbox.cli_perp_demo",
            "quantbox.cli_shared",
        ],
    )
    def test_module_does_not_import_cli(self, module):
        from pathlib import Path

        src = Path(module.replace(".", "/") + ".py")
        text = src.read_text("utf-8")
        assert "from quantbox.cli import" not in text
        assert "import quantbox.cli\n" not in text

    def test_perp_demo_uses_register_not_add_typer(self):
        """顶层命令只能靠 register(app) 搬迁；用 add_typer 会变成 `perp demo` 之类的改名。"""
        from quantbox import cli_perp_demo

        assert callable(cli_perp_demo.register)
        assert not hasattr(cli_perp_demo, "perp_demo_app"), (
            "perp-demo 是顶层命令，不该有子应用"
        )


class TestCliStaysSmaller:
    def test_cli_py_line_budget(self):
        """拆分是为了让上帝模块变小；长回去说明搬迁被回退了。

        阈值是"当前值 + 余量"，不是精确断言：新增命令允许增长，整体回退会红。
        进度：3417（拆分前）→ 3072（qeval）→ 2678（data-ops）→ 2363（perp-data）
        → 1834（perp-demo）。
        """
        from pathlib import Path

        n = len(Path("quantbox/cli.py").read_text("utf-8").splitlines())
        assert n < 1960, f"cli.py 又长回 {n} 行；按域继续拆，不要往里堆"

    @pytest.mark.parametrize(
        "module",
        [
            "cli_crypto_radar", "cli_qeval", "cli_data_ops",
            "cli_perp_data", "cli_perp_demo", "cli_okx_micro", "cli_shared",
        ],
    )
    def test_split_module_exists(self, module):
        from pathlib import Path

        assert Path(f"quantbox/{module}.py").is_file()


class TestTopLevelOrder:
    """顶层命令的 `--help` 顺序 = 声明顺序（Typer 的 TyperGroup 不排序）。

    `perp-demo*` 这 6 个是顶层命令，没法用 add_typer 承载而不改名，所以它们由
    `cli_perp_demo.register(app)` 注册。**这带来一个新的脆弱点**：那一行调用在 cli.py
    里的位置决定了这 6 个命令在 `--help` 里出现的位置。挪动它不会让任何功能测试变红，
    但用户看到的命令表会重排。这里把它钉住。
    """

    EXPECTED_ORDER = [
        "update", "update-pool", "backfill-delisted", "backtest", "snapshot-pit",
        "backfill-events", "snapshot-events", "screen", "ashare-observe",
        "ashare-observe-daily", "ai-review", "exploratory-findings", "event-semantics",
        "screen-backtest",
        "retirement-status", "run-protocol", "adjudicate", "strict-evidence-verify",
        "track-record", "data-contract-check", "track-outcomes", "refresh-industry",
        "ml-train", "event-study", "events", "paper",
        "perp-demo", "perp-demo-supervise", "perp-demo-ws-check", "perp-demo-close",
        "perp-demo-status", "perp-demo-fix-stops",
        "live", "optimize", "news", "dashboard",
        "crypto-radar", "data-archive", "hypothesis", "data-sync",
        "trading-calendar", "corpus-ledger", "perp-data",
        "qeval",
        "v2-miner", "v2-batch", "v2-validation", "v2-paper", "etf-paper",
    ]

    def test_help_order_unchanged(self):
        got = _root().list_commands(None)
        assert got == self.EXPECTED_ORDER, (
            "顶层命令顺序变了。若是有意新增，把名字加进 EXPECTED_ORDER；"
            "若不是，检查 _register_perp_demo(app) 的调用位置有没有被挪动。"
        )

    def test_perp_demo_block_is_contiguous(self):
        got = _root().list_commands(None)
        idx = [i for i, n in enumerate(got) if n.startswith("perp-demo")]
        assert idx == list(range(idx[0], idx[-1] + 1)), (
            f"perp-demo* 不再连续: {idx}；register(app) 应当一次注册全部 6 个"
        )
        assert got[idx[0] - 1] == "paper", "perp-demo 块应紧跟在 paper 之后"
        assert got[idx[-1] + 1] == "live", "perp-demo 块之后应是 live"


class TestSharedHelpersHaveOneHome:
    """`_parse_symbols` 被 17 个函数共用。它必须只有一份实现。

    复制一份到各模块，就会让"同一个 --symbols 写法在不同命令下行为不同"这种 bug 有机可乘，
    而这种 bug 不会让任何测试变红。
    """

    @pytest.mark.parametrize("name", ["_parse_symbols", "_parse_params"])
    def test_defined_only_in_cli_shared(self, name):
        from pathlib import Path

        owners = [
            p.name
            for p in Path("quantbox").glob("cli*.py")
            if f"def {name}(" in p.read_text("utf-8")
        ]
        assert owners == ["cli_shared.py"], f"{name} 有多份实现: {owners}"

    def test_cli_imports_them_from_shared(self):
        from quantbox import cli, cli_perp_data, cli_perp_demo, cli_shared

        assert cli._parse_symbols is cli_shared._parse_symbols
        assert cli._parse_params is cli_shared._parse_params
        assert cli_perp_data._parse_symbols is cli_shared._parse_symbols
        assert cli_perp_demo._parse_symbols is cli_shared._parse_symbols
