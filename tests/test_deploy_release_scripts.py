"""Static safety contracts for the one-click release/rollback tooling.

These tests intentionally run on Windows without SSH, sudo or systemd. They
lock the privileged boundary and the user-facing packaging workflow so a later
edit cannot silently turn the deploy helper into an arbitrary root executor.
"""
from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LINUX = ROOT / "deploy" / "linux"
WINDOWS = ROOT / "deploy" / "windows"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_release_artifacts_are_complete():
    for path in (
        LINUX / "quantbox-release",
        LINUX / "quantbox-release.sudoers",
        LINUX / "install_release_helper.sh",
        LINUX / "quantbox-data-contract.service",
        LINUX / "quantbox-data-contract.timer",
        WINDOWS / "configure_quantbox_server.ps1",
        WINDOWS / "deploy_quantbox_server.ps1",
        WINDOWS / "configure_quantbox_server.bat",
        WINDOWS / "initialize_quantbox_updater.bat",
        WINDOWS / "update_quantbox_server.bat",
        WINDOWS / "rollback_quantbox_server.bat",
        WINDOWS / "status_quantbox_server.bat",
        WINDOWS / "rainyun-deploy.example.json",
        WINDOWS / "README.md",
        WINDOWS / "public_entrance.ps1",
        WINDOWS / "install_public_entrance.bat",
        WINDOWS / "check_public_entrance.bat",
        WINDOWS / "disable_public_entrance.bat",
        LINUX / "public_entrance" / "install_public_entrance.sh",
        LINUX / "public_entrance" / "Caddyfile.template",
    ):
        assert path.is_file(), f"missing deployment artifact: {path}"


def test_sudoers_exposes_only_root_owned_release_helper():
    lines = [
        line.strip()
        for line in _read(LINUX / "quantbox-release.sudoers").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines == [
        "quantops ALL=(root) NOPASSWD: /usr/local/sbin/quantbox-release"
    ]
    assert "/bin/bash" not in lines[0]
    assert "/usr/bin/python" not in lines[0]


def test_initializer_freezes_units_without_touching_active_services():
    script = _read(LINUX / "install_release_helper.sh")
    assert "unit-backups/legacy" in script
    assert "unit-bundles" in script
    assert "bundle_hash" in script
    assert "visudo -cf" in script
    assert "install -o root -g root -m 0755" in script
    assert "systemctl" not in script
    assert "daemon-reload" in script  # explicitly documented as not performed
    assert "restart or" in script
    assert ".absent-${unit}" in script
    assert 'record_legacy_unit "${LEGACY}" "${unit}"' in script


def test_release_helper_has_fixed_paths_and_strict_inputs():
    script = _read(LINUX / "quantbox-release")
    for contract in (
        "BASE=/opt/quantbox",
        "STATE=/var/lib/quantbox",
        "INCOMING=${STATE}/incoming",
        "MAX_ARCHIVE_BYTES",
        "archive must be under ${INCOMING}",
        "archive owner must be quantops",
        "sha256 mismatch",
        "unexpected archive name",
        "invalid restart scope",
        "archive links/devices are forbidden",
        "archive expands beyond 250 MiB",
    ):
        assert contract in script
    assert re.search(r"(^|[;\s])eval(\s|$)", script) is None


def test_release_archive_cannot_carry_runtime_or_secret_state():
    script = _read(LINUX / "quantbox-release")
    for forbidden in (
        '"data"',
        '"logs"',
        '"reports"',
        '"references"',
        '"okx_demo_config.json"',
        '"live_config.json"',
        '"notify_config.json"',
        '"ashare_holdings.json"',
        '"TRADING_PAUSE"',
    ):
        assert forbidden in script
    assert "posix.is_absolute()" in script
    assert '".." in posix.parts' in script


def test_uploaded_release_cannot_replace_root_systemd_policy():
    script = _read(LINUX / "quantbox-release")
    assert "BUNDLES=${STATE}/unit-bundles" in script
    assert 'activate_units "${BUNDLES}/${unit_hash}"' in script
    assert 'release_hash=$(bundle_hash "${release}/deploy/linux")' in script
    assert "trusted unit bundle owner mismatch" in script
    assert "release changes systemd policy" in script
    assert 'activate_units "${release}"' not in script
    assert re.search(r'install .*"\$\{source\}/\$\{unit\}"', script)
    assert "quantbox-data-contract.service" in script
    assert "quantbox-data-contract.timer" in script
    assert 'b"\\0<ABSENT>\\0"' in script
    assert 'for candidate in "${BUNDLES}"/*' in script


def test_root_helper_and_sudoers_drift_require_reinitialization():
    script = _read(LINUX / "quantbox-release")
    assert "verify_root_policy" in script
    assert "cmp -s" in script
    assert "/usr/local/sbin/quantbox-release" in script
    assert "/etc/sudoers.d/quantbox-release" in script
    assert "release helper changed; run the one-time initializer as root first" in script
    assert script.index('verify_root_policy "${stage}"') < script.index(
        'atomic_link "releases/${commit}"'
    )
    assert "first data-contract timer migration requires scope=all" in script


def test_data_is_persistent_and_switch_happens_only_after_checks():
    script = _read(LINUX / "quantbox-release")
    for name in ("data", "logs", "reports"):
        assert 'ln -s "${BASE}/${name}" "${stage}/${name}"' in script
        assert f"rm -rf /opt/quantbox/{name}" not in script
    smoke = script.index("qeval smoke")
    switch = script.index('atomic_link "releases/${commit}"')
    health = script.index('health_check "${scope}"')
    state_write = script.index('"${commit}" > "${CURRENT_FILE}.tmp"')
    assert smoke < switch < health < state_write


def test_dashboard_health_waits_for_application_readiness_before_rollback():
    script = _read(LINUX / "quantbox-release")
    start = script.index("health_check()")
    end = script.index("restore_target()", start)
    health = script[start:end]
    assert "deadline=$((SECONDS + 45))" in health
    assert "while (( SECONDS < deadline ))" in health
    assert "systemctl is-active --quiet quantbox-dashboard.service" in health
    assert "--connect-timeout 1 --max-time 2" in health
    assert "dashboard health check timed out after 45s" in health
    assert "--retry 12" not in health
    assert "systemctl is-active --quiet quantbox-data-contract.timer" in health
    assert "if [[ -f /etc/systemd/system/quantbox-data-contract.timer ]]" in health


def test_okx_health_check_runs_from_current_release_directory():
    script = _read(LINUX / "quantbox-release")
    start = script.index("health_check()")
    end = script.index("restore_target()", start)
    health = script[start:end]
    assert '(cd "${CURRENT_LINK}" && timeout 5s ./.venv/bin/python -m quantbox.cli' in health
    assert "perp-data okx-micro-audit" in health


def test_failed_switch_restores_previous_release_and_manual_rollback_exists():
    script = _read(LINUX / "quantbox-release")
    assert "flock -n 9" in script
    assert "another deploy/rollback is already running" in script
    assert "trap on_deploy_exit EXIT" in script
    assert 'DEPLOY_CLEANUP_SWITCHED=0' in script
    assert 'DEPLOY_CLEANUP_SWITCHED=1' in script
    assert 'DEPLOY_CLEANUP_OLD_COMMIT=${old_commit}' in script
    assert 'restore_target "${DEPLOY_CLEANUP_OLD_COMMIT}"' in script
    assert "local switched=0" not in script
    assert "deploy failed after switch; restoring" in script
    assert 'ROLLBACK_CLEANUP_CURRENT=${current}' in script
    assert 'ROLLBACK_CLEANUP_STARTED=1' in script
    assert 'restore_target "${ROLLBACK_CLEANUP_CURRENT}"' in script
    assert "local rollback_started=1" not in script
    assert 'restore_target "${previous}"' in script
    assert "rollback failed; restoring" in script
    assert "ROLLBACK_OK" in script
    assert "legacy unit backup missing" in script
    assert "activate_legacy_units" in script
    assert ".absent-${unit}" in script
    assert 'systemctl disable --now "${unit}"' in script
    assert 'systemctl enable --now quantbox-data-contract.timer' in script


def test_windows_config_is_external_and_contains_no_password():
    configure = _read(WINDOWS / "configure_quantbox_server.ps1")
    deploy = _read(WINDOWS / "deploy_quantbox_server.ps1")
    example = _read(WINDOWS / "rainyun-deploy.example.json")
    for text in (configure, deploy):
        assert '".quantbox' in text
        assert "rainyun-deploy.json" in text
    assert "Read-Host" in configure
    assert "identityFile" in configure
    assert "password" not in example.lower()
    assert "private-key content" in configure


def test_windows_deployer_uses_clean_head_and_strict_ssh():
    script = _read(WINDOWS / "deploy_quantbox_server.ps1")
    for contract in (
        '"BatchMode=yes"',
        '"IdentitiesOnly=yes"',
        '"StrictHostKeyChecking=yes"',
        'git" @("rev-parse", "HEAD")',
        'git" @("archive", "--format=tar.gz"',
        "Get-FileSha256",
        'Invoke-External "scp"',
        "sudo -n /usr/local/sbin/quantbox-release deploy",
        "Uncommitted files are NOT included",
        "tests/test_deploy_release_scripts.py",
        '"qeval", "smoke"',
    ):
        assert contract in script
    assert "quantbox-data" not in script
    assert 'Invoke-External "scp" ($sshBase + @($archive' in script
    assert "okx_demo_config" not in script


def test_windows_deployer_hashes_without_powershell_module_autoloading():
    """The -NoProfile Windows PowerShell path must not rely on cmdlet auto-loading."""
    script = _read(WINDOWS / "deploy_quantbox_server.ps1")
    assert "function Get-FileSha256" in script
    assert "[Security.Cryptography.SHA256]::Create()" in script
    assert "Get-FileHash -LiteralPath" not in script
    assert script.index("function Get-FileSha256") < script.index(
        "$sha = Get-FileSha256 -Path $archive"
    )
    assert "Unexpected archive SHA256" in script


def test_windows_initializer_uploads_trusted_unit_bundle():
    script = _read(WINDOWS / "deploy_quantbox_server.ps1")
    assert 'git" @(' in script
    assert '"archive", "--format=tar.gz"' in script
    assert '$commit, "deploy/linux"' in script
    assert '--strip-components=2' in script
    assert r'Get-ChildItem -LiteralPath (Join-Path $repo "deploy\linux")' not in script
    assert "install_release_helper.sh" in script
    assert "sudo /bin/bash" in script


def test_batch_wrappers_select_expected_modes():
    expected = {
        "initialize_quantbox_updater.bat": ("deploy_quantbox_server.ps1", "Initialize"),
        "update_quantbox_server.bat": ("deploy_quantbox_server.ps1", "Deploy"),
        "rollback_quantbox_server.bat": ("deploy_quantbox_server.ps1", "Rollback"),
        "status_quantbox_server.bat": ("deploy_quantbox_server.ps1", "Status"),
        "install_public_entrance.bat": ("public_entrance.ps1", "Install"),
        "check_public_entrance.bat": ("public_entrance.ps1", "Check"),
        "disable_public_entrance.bat": ("public_entrance.ps1", "Disable"),
    }
    for name, (script, mode) in expected.items():
        text = _read(WINDOWS / name)
        assert f'"%~dp0{script}"' in text, name
        assert f"-Mode {mode}" in text, name
        assert "pause" in text, name
        assert text.isascii(), name


def test_public_entrance_wrapper_uploads_committed_kit_and_uses_one_sudo_window():
    raw = (WINDOWS / "public_entrance.ps1").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "含中文的 ps1 要存为带 BOM 的 UTF-8（Windows PowerShell 5.1）"
    script = raw.decode("utf-8-sig")
    for contract in (
        '"archive", "--format=tar.gz"',
        '"deploy/linux/public_entrance"',
        "--strip-components=3",
        '"BatchMode=yes"',
        '"IdentitiesOnly=yes"',
        '"StrictHostKeyChecking=yes"',
        "install_public_entrance.sh preflight",
        "-t $server.Target",
        "sudo /bin/bash $remoteDir/install_public_entrance.sh install",
        "sudo /bin/bash $remoteDir/install_public_entrance.sh disable",
        "public-entrance.json",
        "rainyun-deploy.json",
        "cloudflare-dns.com",
        "--ssl-no-revoke",
    ):
        assert contract in script, contract
    # 只读预检用 BatchMode SSH，在打开要输 sudo 密码的窗口之前
    assert script.index("install_public_entrance.sh preflight") < script.index(
        "sudo /bin/bash $remoteDir/install_public_entrance.sh install")
    # 不写死主机名或 IP（2.5.29.17 是证书 SAN 扩展的 OID）；不碰密码
    assert "private-prod.example" not in script
    assert set(re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", script)) <= {"2.5.29.17"}
    assert "basic_auth" not in script and "hash-password" not in script

# --- 部署门槛的依赖必须在 requirements.txt 里 ---------------------------------
#
# 2026-07-27 真实事故: 把 pytest 拆到 requirements-dev.txt 并注明"服务器不需要",
# 部署随即以 `No module named pytest` 失败(旧版被正确保留)。原因是发布助手在
# **release venv** 里跑 pytest 作为切换前的硬门槛, 而那个 venv 只按 requirements.txt
# 构建。下面的断言从脚本本身推导出这条不变量, 而不是把 "pytest" 写死 ——
# 否则将来门槛换成 `-m coverage` / `-m mypy` 时同样的错会重演。

# 模块名 -> 分发包名(仅需登记不同名的情况)
_MODULE_TO_DIST = {"pytest": "pytest", "coverage": "coverage", "mypy": "mypy"}


def _release_venv_modules() -> set[str]:
    """发布助手通过 release venv 调起的 `-m <module>`（不含本仓库自己的包）。"""
    text = _read(LINUX / "quantbox-release")
    mods = set()
    # 形如: runuser -u quantbox -- "${stage}/.venv/bin/python" -m pytest \
    for m in re.finditer(r"\.venv/bin/python\"?\s+-m\s+([A-Za-z_][\w.]*)", text):
        mod = m.group(1).split(".")[0]
        if mod != "quantbox":  # 本仓库随发布包一起上去, 不由 pip 提供
            mods.add(mod)
    return mods


def test_deploy_gate_modules_are_pinned_in_runtime_requirements():
    mods = _release_venv_modules()
    assert mods, (
        "没能从 quantbox-release 里解析出任何 release venv 调起的模块 —— "
        "解析规则可能已失效, 这条守卫会变成永真"
    )
    runtime = _read(ROOT / "requirements.txt")
    for mod in sorted(mods):
        dist = _MODULE_TO_DIST.get(mod, mod)
        assert re.search(rf"^{re.escape(dist)}==", runtime, re.M), (
            f"发布助手会在 release venv 里跑 `-m {mod}`, 但 {dist} 不在 "
            f"requirements.txt 里。该 venv 只按 requirements.txt 构建"
            f"(quantbox-release 的 pip install -r)，所以部署会以 "
            f"`No module named {mod}` 失败。"
        )


def test_dev_only_requirements_do_not_claim_the_server_needs_nothing():
    """requirements-dev.txt 不得再声称"服务器不需要"这类绝对话术。

    那句注释正是上次事故的根源: 它把一个**部署门槛依赖**归类成了开发便利品。
    """
    dev = _read(ROOT / "requirements-dev.txt")
    for mod in sorted(_release_venv_modules()):
        dist = _MODULE_TO_DIST.get(mod, mod)
        assert not re.search(rf"^{re.escape(dist)}==", dev, re.M), (
            f"{dist} 被放回 requirements-dev.txt 了; 它是部署门槛依赖"
        )


def test_release_venv_is_built_from_runtime_requirements_only():
    """钉住"venv 只按 requirements.txt 构建"这个前提本身。

    若发布助手改成也装 requirements-dev.txt, 上面两条的理由就变了, 应当一起更新。
    """
    text = _read(LINUX / "quantbox-release")
    installs = re.findall(r"pip install\s+-r\s+\"?\$\{stage\}/([\w.-]+)", text)
    assert installs == ["requirements.txt"], (
        f"release venv 的依赖来源变了: {installs}. "
        "请同步更新本文件里关于部署门槛依赖的三条断言。"
    )
