"""deploy/linux systemd 部署物的可审计不变式测试（v46t D1）。

不依赖 systemd（本地 Windows 也能跑）：按纯文本校验关键安全/口径约束，防止部署物
悄悄绑 0.0.0.0、自动 enable/start、把 exec-audit 退出2改成成功、或改动 60s/预算口径。
"""
from __future__ import annotations

from pathlib import Path

import pytest

_DEPLOY = Path(__file__).resolve().parents[1] / "deploy" / "linux"

_UNITS = [
    "quantbox-dashboard.service",
    "quantbox-exec-bootstrap.service",
    "quantbox-exec-watch.service",
    "quantbox-ashare-trigger.service",
    "quantbox-ashare-trigger.timer",
    "quantbox-exec-audit.service",
    "quantbox-exec-audit.timer",
    "quantbox-data-contract.service",
    "quantbox-data-contract.timer",
    "quantbox-strict-replay.service",
    "quantbox-strict-replay.timer",
    "quantbox-trading-calendar.service",
    "quantbox-trading-calendar.timer",
    "quantbox-corpus-maintenance.service",
    "quantbox-corpus-maintenance.timer",
    "quantbox-oi-collect.service",
    "quantbox-oi-collect.timer",
    "quantbox-liquidation-collect.service",
    "quantbox-liquidation-collect.timer",
    "quantbox-rubik-stats-collect.service",
    "quantbox-rubik-stats-collect.timer",
    "quantbox-binance-liq-watch.service",
    "quantbox-binance-liq-audit.service",
    "quantbox-binance-liq-audit.timer",
    "quantbox-okx-micro-watch.service",
    "quantbox-okx-micro-audit.service",
    "quantbox-okx-micro-audit.timer",
    "quantbox-okx-micro-universe-watch.service",
    "quantbox-okx-micro-universe-audit.service",
    "quantbox-okx-micro-universe-audit.timer",
    "quantbox-taker-shadow-status.service",
    "quantbox-taker-shadow-status.timer",
    "quantbox-market-brief.service",
    "quantbox-market-brief.timer",
    "quantbox-perp-refresh.service",
    "quantbox-perp-refresh.timer",
    "quantbox-paper-trading.service",
    "quantbox-paper-trading.timer",
]


def _read(name: str) -> str:
    return (_DEPLOY / name).read_text(encoding="utf-8")


def _section(text: str, name: str) -> str:
    """返回 [name] 段的正文（到下一个 [ 段或文件末尾）。"""
    lines = text.splitlines()
    out, in_sec = [], False
    for ln in lines:
        s = ln.strip()
        if s.startswith("[") and s.endswith("]"):
            in_sec = (s == f"[{name}]")
            continue
        if in_sec:
            out.append(ln)
    return "\n".join(out)


def _noncomment(text: str) -> str:
    """去掉注释行后的正文（用于"必须不含"类断言，避免说明性注释误伤）。"""
    return "\n".join(
        ln for ln in text.splitlines()
        if not ln.strip().startswith("#") and not ln.strip().startswith(";")
    )


def _has_section(text: str, name: str) -> bool:
    """是否存在真正的 [name] 段头（整行等于 [name]，非注释里提到）。"""
    return any(ln.strip() == f"[{name}]" for ln in text.splitlines())


def _directives(text: str, key: str) -> list[str]:
    """收集所有 `key=...` 指令的值（systemd 允许重复键）。忽略注释行。"""
    vals = []
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("#") or s.startswith(";"):
            continue
        if "=" in s:
            k, v = s.split("=", 1)
            if k.strip() == key:
                vals.append(v.strip())
    return vals


def test_all_units_present():
    for u in _UNITS:
        assert (_DEPLOY / u).exists(), f"缺少部署物 {u}"
    assert (_DEPLOY / "install.sh").exists()
    assert (_DEPLOY / "README.md").exists()


@pytest.mark.parametrize("unit", _UNITS)
def test_no_unit_binds_all_interfaces(unit):
    assert "0.0.0.0" not in _noncomment(_read(unit)), f"{unit} 不得绑定 0.0.0.0"


@pytest.mark.parametrize("unit", [u for u in _UNITS if u.endswith(".service")])
def test_services_run_as_quantbox_and_hardened(unit):
    text = _read(unit)
    svc = _section(text, "Service")
    assert "User=quantbox" in text, f"{unit} 必须以 quantbox 用户运行"
    for key in ("NoNewPrivileges=true", "PrivateTmp=true", "ProtectHome=true",
                "ProtectSystem=strict"):
        assert key in svc, f"{unit} 缺少加固项 {key}"
    address_families = _directives(svc, "RestrictAddressFamilies")
    if unit == "quantbox-taker-shadow-status.service":
        assert address_families == ["AF_UNIX"]
    else:
        assert address_families == ["AF_UNIX AF_INET AF_INET6"]


def test_dashboard_loopback_only():
    text = _read("quantbox-dashboard.service")
    exec_start = _directives(_section(text, "Service"), "ExecStart")[0]
    assert "--host 127.0.0.1" in exec_start
    assert "--port 8321" in exec_start
    assert exec_start.startswith("/opt/quantbox/current/.venv/bin/python -m quantbox.cli dashboard")


def test_exec_bootstrap_is_oneshot_and_never_enabled():
    text = _read("quantbox-exec-bootstrap.service")
    assert "Type=oneshot" in _section(text, "Service")
    # 绝不能有 [Install] 段（否则可被 enable）
    assert not _has_section(text, "Install")
    exec_start = _directives(_section(text, "Service"), "ExecStart")[0]
    assert "perp-data exec-update" in exec_start
    assert "--symbols BTC/USDT,ETH/USDT" in exec_start


def test_exec_watch_restart_and_signal():
    text = _read("quantbox-exec-watch.service")
    svc = _section(text, "Service")
    assert "Restart=on-failure" in svc
    assert "RestartSec=30" in svc
    assert "KillSignal=SIGINT" in svc
    assert "TimeoutStopSec=30" in svc
    exec_start = _directives(svc, "ExecStart")[0]
    assert "perp-data exec-watch" in exec_start
    assert "--symbols BTC/USDT,ETH/USDT" in exec_start
    # 不得在 unit 里改 cadence/iterations（60s/预算冻结在代码）
    assert "--iterations" not in exec_start
    assert _has_section(text, "Install")  # watch 需要 enable 常驻


def test_ashare_trigger_runs_deterministic_observe_daily():
    """S2: 触发器改跑确定性 CLI 编排(交易日校验->快照->固定观察), 而非进程内 API。"""
    text = _read("quantbox-ashare-trigger.service")
    svc = _section(text, "Service")
    exec_start = _directives(svc, "ExecStart")[0]
    assert exec_start.startswith("/opt/quantbox/current/.venv/bin/python")
    assert "ashare-observe-daily" in exec_start
    # observe-daily 自己做交易日校验; 不再依赖进程内 dashboard API。
    body = _noncomment(text)
    assert "/api/startup-data/trigger" not in body
    # oneshot 需要写观察报告/状态。
    assert "ReadWritePaths=/opt/quantbox/data /opt/quantbox/reports /opt/quantbox/logs" in svc
    # 失败(exit 2)必须暴露为 systemd 失败并由 timer 重试, 不得被 SuccessExitStatus 吞掉。
    assert "SuccessExitStatus" not in svc
    assert not _has_section(text, "Install")  # 由 timer 驱动


def test_ashare_timer_shanghai_weekday_persistent():
    text = _read("quantbox-ashare-trigger.timer")
    cals = _directives(_section(text, "Timer"), "OnCalendar")
    assert len(cals) == 7
    for c in cals:
        assert "Asia/Shanghai" in c
    # 早间恢复三次（2026-08-22 起）：一次是 2026-08-13 丢失 PIT 的单点
    for hhmm in ("06:10", "07:10", "08:10"):
        assert any(c.startswith("Mon..Sat") and hhmm in c for c in cals), f"缺少早间尝试 {hhmm}"
    for hhmm in ("15:40", "16:10", "16:40", "17:10"):
        assert any(c.startswith("Mon..Fri") and hhmm in c for c in cals), f"缺少触发时间 {hhmm}"
    assert "Persistent=true" in _section(text, "Timer")


def test_morning_recovery_attempts_stay_inside_the_legal_pit_window():
    """算出来而不是声称：最后一次早间尝试必须早于 09:15 那条硬截止。

    `select_daily_observation_date` 在 09:15 之后拒绝历史目标日期——因为那之后
    现货快照不再代表上一场收盘。**加密尝试次数是合法的，把截止线往后挪不是**：
    后者等于把当场行情贴上前一天的标签，正是观察器拒绝做的事。
    """
    from quantbox.production.ashare_observer import select_daily_observation_date

    timer = _section(_read("quantbox-ashare-trigger.timer"), "Timer")
    cals = _directives(timer, "OnCalendar")

    def _hhmm(c: str) -> tuple[int, int]:
        token = [t for t in c.split() if ":" in t][0]
        h, m = token.split(":")[:2]
        return int(h), int(m)

    morning = [_hhmm(c) for c in cals if _hhmm(c) < (12, 0)]
    assert len(morning) == 3, morning
    assert max(morning) < (9, 15), f"最后一次早间尝试 {max(morning)} 越过 09:15 截止"
    # 抖动会把触发往后推；这个 timer 刻意不设 RandomizedDelaySec
    assert "RandomizedDelaySec" not in timer

    # 截止线本体（不是注释）：09:15 之后请求历史日期必须被拒
    from datetime import datetime
    from zoneinfo import ZoneInfo

    tz = ZoneInfo("Asia/Shanghai")
    with pytest.raises(Exception, match="recovery window closed"):
        select_daily_observation_date(
            now=datetime(2026, 8, 14, 9, 16, tzinfo=tz),
            trade_dates=("2026-08-13", "2026-08-14"),
            requested_date="2026-08-13",
        )


def test_afternoon_attempts_sit_after_the_same_day_close_cutoff():
    """算出来而不是声称：第一条盘后尝试必须晚于"当日收盘快照"的时间窗。

    `select_daily_observation_date` 在 15:10 之前拒绝"今天"这个目标（盘内看不到收盘价）。
    若有人把 15:40 那次提前到收盘前，守卫会拒绝、当天什么也抓不到；这条把两者的
    关系钉住，避免"定时器改了、守卫没跟上"或者反过来。
    """
    from quantbox.production.ashare_observer import SAME_DAY_CLOSE_CUTOFF

    timer = _section(_read("quantbox-ashare-trigger.timer"), "Timer")
    cals = _directives(timer, "OnCalendar")

    def _hhmm(c: str) -> tuple[int, int]:
        token = [t for t in c.split() if ":" in t][0]
        h, m = token.split(":")[:2]
        return int(h), int(m)

    afternoon = [_hhmm(c) for c in cals if _hhmm(c) >= (12, 0)]
    assert afternoon, afternoon
    cutoff = (SAME_DAY_CLOSE_CUTOFF.hour, SAME_DAY_CLOSE_CUTOFF.minute)
    assert min(afternoon) >= cutoff, f"最早的盘后尝试 {min(afternoon)} 早于 {cutoff} 截止"


def test_gap_monitor_deadline_sits_after_the_last_morning_attempt():
    """三处口径不得漂移：最后一次早间尝试 < 到期截止 < 正式检查时刻。

    这条钉住的是 2026-08-22 那次联动改动的**关系**而不是三个字面量：早间尝试从
    1 次加到 3 次时，若忘了把 `RECOVERY_DEADLINE`（与 maintenance 的检查时刻）
    一起往后挪，监控就会在 07:10/08:10 还要去补的时候先宣布 overdue —— 假红。
    """
    from quantbox.production.corpus_gap_monitor import RECOVERY_DEADLINE

    def _hhmm(c: str) -> tuple[int, int]:
        token = [t for t in c.split() if ":" in t][0]
        h, m = token.split(":")[:2]
        return int(h), int(m)

    trigger = _directives(
        _section(_read("quantbox-ashare-trigger.timer"), "Timer"), "OnCalendar"
    )
    last_morning = max(t for t in (_hhmm(c) for c in trigger) if t < (12, 0))
    deadline = (RECOVERY_DEADLINE.hour, RECOVERY_DEADLINE.minute)
    maintenance = [
        _hhmm(c)
        for c in _directives(
            _section(_read("quantbox-corpus-maintenance.timer"), "Timer"), "OnCalendar"
        )
        if _hhmm(c) < (12, 0)
    ]
    assert len(maintenance) == 1, maintenance
    assert last_morning < deadline, (last_morning, deadline)
    assert deadline < maintenance[0], (deadline, maintenance[0])


def test_exec_audit_keeps_exit2_honest():
    text = _read("quantbox-exec-audit.service")
    svc = _section(text, "Service")
    assert "SuccessExitStatus=2" in svc
    exec_start = _directives(svc, "ExecStart")[0]
    assert "perp-data exec-audit" in exec_start
    assert not _has_section(text, "Install")  # 由 timer 驱动


def test_exec_audit_timer_utc_daily():
    text = _read("quantbox-exec-audit.timer")
    cals = _directives(_section(text, "Timer"), "OnCalendar")
    assert cals and all("UTC" in c for c in cals)
    assert "00:10" in cals[0]
    assert "Persistent=true" in _section(text, "Timer")


def test_data_contract_service_is_restricted_and_keeps_skip_nonzero():
    text = _read("quantbox-data-contract.service")
    svc = _section(text, "Service")
    exec_start = _directives(svc, "ExecStart")[0]
    assert exec_start.endswith("data-contract-check --trigger systemd_weekly")
    assert "ReadWritePaths=/opt/quantbox/logs" in svc
    assert "/opt/quantbox/data" not in svc
    assert "/opt/quantbox/reports" not in svc
    assert "SuccessExitStatus" not in svc
    assert "CapabilityBoundingSet=" in svc
    assert "UMask=0077" in svc
    assert not _has_section(text, "Install")


def test_data_contract_timer_is_weekly_shanghai_and_persistent():
    text = _read("quantbox-data-contract.timer")
    timer = _section(text, "Timer")
    calendars = _directives(timer, "OnCalendar")
    assert calendars == ["Sun *-*-* 03:20:00 Asia/Shanghai"]
    assert "Persistent=true" in timer
    assert "Unit=quantbox-data-contract.service" in timer
    assert "RandomizedDelaySec=20min" in timer


def test_install_script_does_not_auto_enable_or_start():
    sh = _read("install.sh")
    # 安装脚本只 copy + daemon-reload；不得自动 enable/start（回显说明文字除外）
    for ln in sh.splitlines():
        s = ln.strip()
        if s.startswith("#") or s.startswith("echo"):
            continue
        assert "systemctl enable" not in s, "install.sh 不得自动 enable"
        assert "systemctl start" not in s, "install.sh 不得自动 start"
    assert "systemctl daemon-reload" in sh


@pytest.mark.parametrize("unit", [u for u in _UNITS if u.endswith(".service")])
def test_execstart_uses_project_venv_or_curl(unit):
    exec_starts = _directives(_section(_read(unit), "Service"), "ExecStart")
    assert exec_starts, f"{unit} 缺 ExecStart"
    for es in exec_starts:
        # systemd 允许 ExecStart 前缀修饰符(@ - : + ! !!)；校验路径前先剥离。
        cmd = es.lstrip("@-:+!").lstrip()
        assert cmd.startswith("/opt/quantbox/current/.venv/bin/python") or cmd.startswith("/usr/bin/curl"), (
            f"{unit} ExecStart 必须用项目 venv 或系统 curl 绝对路径: {es}"
        )


@pytest.mark.parametrize(
    "unit",
    [u for u in _UNITS if u.endswith(".service") and u != "quantbox-ashare-trigger.service"],
)
def test_python_services_use_atomic_current_release(unit):
    text = _read(unit)
    assert "WorkingDirectory=/opt/quantbox/current" in _section(text, "Service")
    assert "file:///opt/quantbox/current/deploy/linux/README.md" in text

def test_strict_replay_service_can_write_reports_but_not_data():
    """严格回放是**只读研究**：能写自己的审计制品，不能碰不可重建语料。

    这个 unit 的存在理由值得记住：`retirement-status` 的 `independent_signal_dates`
    取自 reports/automation/strict_pit_replay/ 下最新的审计制品，而服务器上**没有任何
    东西在写它**——2026-07-27 实测 PIT 快照已积累到 12 个、计数却仍是 0。手工跑也不行：
    reports/ 属主是 quantbox，运维壳(quantops)算得出结果却在落盘时 PermissionError。
    所以必须有一个以 quantbox 身份运行的 unit。
    """
    text = _read("quantbox-strict-replay.service")
    svc = _section(text, "Service")
    assert "Type=oneshot" in svc
    exec_start = _directives(svc, "ExecStart")[0]
    assert exec_start.startswith("/opt/quantbox/current/.venv/bin/python")
    assert "screen-backtest --strict-pit-replay" in exec_start
    assert "ReadWritePaths=/opt/quantbox/reports" in svc
    for granted in _directives(svc, "ReadWritePaths"):
        assert "/opt/quantbox/data" not in granted, (
            "严格回放拿到了 data/ 写权限；只读诊断不得能修改它所读的不可重建语料"
        )
    assert not _has_section(text, "Install")  # 由 timer 驱动


def test_strict_replay_keeps_exit2_as_immature_not_success():
    """exit 2 = 数据门槛未过，是**预期**状态，但不得被读成"可用于推断"。

    与 exec-audit 同一处理：SuccessExitStatus 只让 systemd 不每天报失败，
    真正的判定写在审计制品的 valid_for_inference 里。
    """
    body = _noncomment(_read("quantbox-strict-replay.service"))
    assert "SuccessExitStatus=2" in body
    # 不得把并行打满：诊断不能饿死同机的采集与常驻 watch
    assert "--workers" not in body


def test_strict_replay_timer_runs_after_the_last_observation_window():
    """必须晚于 ashare-trigger 的最后一次触发；早于它就会在当天快照落盘前跑。"""
    text = _read("quantbox-strict-replay.timer")
    timer = _section(text, "Timer")
    cals = _directives(timer, "OnCalendar")
    assert len(cals) == 1
    cal = cals[0]
    assert "Asia/Shanghai" in cal
    assert cal.startswith("Mon..Fri"), "只在交易日跑"
    assert "Persistent=true" in timer, (
        "缺 Persistent：宿主停机或部署窗口错过一次，信号日计数就会静默停止推进"
    )
    assert "Unit=quantbox-strict-replay.service" in timer

    def _hhmm(c: str) -> tuple[int, int]:
        token = [t for t in c.split() if ":" in t][0]
        h, m = token.split(":")[:2]
        return int(h), int(m)

    trigger_cals = _directives(
        _section(_read("quantbox-ashare-trigger.timer"), "Timer"), "OnCalendar"
    )
    last_trigger = max(_hhmm(c) for c in trigger_cals if c.startswith("Mon..Fri"))
    assert _hhmm(cal) > last_trigger, (
        f"回放时点 {_hhmm(cal)} 不晚于观察触发器最后一次 {last_trigger}"
    )


def _files_declaring_units() -> list[Path]:
    """deploy/linux 下所有自带 `UNITS=(` 数组的脚本。

    有**两处**独立的清单必须与磁盘一致：`quantbox-release`(驱动 activate_units 与可信
    bundle 哈希)与 `install_release_helper.sh`(一次性 root 初始化时打 bundle)。
    这里从内容发现它们，而不是写死两个文件名——将来出现第三份也会被兜住。
    """
    return sorted(
        p for p in _DEPLOY.iterdir()
        if p.is_file() and p.suffix in ("", ".sh") and "UNITS=(" in p.read_text("utf-8")
    )


def test_every_units_list_matches_the_unit_files_on_disk():
    """所有 UNITS 清单都必须与磁盘上的 unit 文件一致。

    2026-07-28 真实事故：新增 strict-replay 一对 unit 时只改了 `quantbox-release` 的
    清单，漏了 `install_release_helper.sh` 的。结果 initializer 打出的仍是旧的九单元
    bundle（哈希与既有 bundle 逐字节相同），随后发布继续以
    "release changes systemd policy" 拒绝——**本地测试全绿**，因为当时这条断言只读了
    两份清单中的一份。
    """
    on_disk = sorted(
        p.name for p in _DEPLOY.iterdir() if p.suffix in (".service", ".timer")
    )
    assert on_disk, "deploy/linux 下没有 unit 文件，断言会变成永真"

    declaring = _files_declaring_units()
    assert len(declaring) >= 2, (
        f"只发现 {[p.name for p in declaring]} 声明了 UNITS；"
        "预期至少 quantbox-release 与 install_release_helper.sh 两处"
    )
    for path in declaring:
        text = path.read_text("utf-8")
        missing = [n for n in on_disk if n not in text]
        assert not missing, f"{path.name} 的 UNITS 缺 {missing}"

    assert sorted(_UNITS) == on_disk, (
        f"_UNITS 与磁盘不一致: 测试多 {sorted(set(_UNITS) - set(on_disk))}, "
        f"磁盘多 {sorted(set(on_disk) - set(_UNITS))}"
    )

def _restart_scope_all_branch() -> str:
    """`restart_scope()` 的 `all)` 分支正文。

    启用是**逐个写在这里的内联命令**，不是遍历 UNITS —— 所以扫 `UNITS=(` 数组的守卫
    看不到它。2026-07-28 真实事故：strict-replay 一对 unit 装上了却是
    disabled/inactive，因为这一支漏了它。
    """
    text = _read("quantbox-release")
    start = text.index("restart_scope()")
    body = text[start:]
    i = body.index("    all)")
    j = body.index(";;", i)
    return body[i:j]


def test_every_timer_gets_enabled_on_deploy():
    """UNITS 里每个 .timer 都必须出现在 restart_scope 的 all) 分支。

    漏了的后果不是报错，而是**装上但永不运行** —— 最难发现的那种失败。
    """
    branch = _restart_scope_all_branch()
    timers = [u for u in _UNITS if u.endswith(".timer")]
    assert timers, "没有 timer，断言会变成永真"
    missing = [t for t in timers if t not in branch]
    assert not missing, (
        f"restart_scope 的 all) 分支没有启用 {missing}；"
        "activate_units 只安装文件不 enable，这些 timer 会以 disabled 状态上线"
    )


# 最初九个 unit：在它们之后加入的每一个都必须有回滚兼容分支
_ORIGINAL_NINE = frozenset({
    "quantbox-dashboard.service",
    "quantbox-exec-bootstrap.service",
    "quantbox-exec-watch.service",
    "quantbox-ashare-trigger.service",
    "quantbox-ashare-trigger.timer",
    "quantbox-exec-audit.service",
    "quantbox-exec-audit.timer",
    "quantbox-data-contract.service",
    "quantbox-data-contract.timer",
})


def test_rubik_stats_collect_mirrors_oi_discipline():
    """与 oi-collect 同族：同 35 币清单、每日 UTC、失败保持红、由 timer 驱动。"""
    svc = _read("quantbox-rubik-stats-collect.service")
    timer = _read("quantbox-rubik-stats-collect.timer")
    exec_start = _directives(_section(svc, "Service"), "ExecStart")[0]
    assert "perp-data rubik-stats-update" in exec_start
    assert "--kinds long_short,taker_volume" in exec_start
    oi_exec = _directives(_section(_read("quantbox-oi-collect.service"), "Service"), "ExecStart")[0]
    oi_ccys = [t for t in oi_exec.split() if t.startswith("AAVE")][0]
    assert oi_ccys in exec_start, "rubik stats 的 ccy 清单必须与 oi-collect 完全一致"
    assert "SuccessExitStatus" not in _noncomment(_section(svc, "Service"))
    assert not _has_section(svc, "Install")
    assert "OnCalendar=*-*-* 00:30:00 UTC" in _section(timer, "Timer")
    assert "Persistent=true" in _section(timer, "Timer")


def test_binance_liq_watch_is_resident_and_has_watchdog():
    watch = _read("quantbox-binance-liq-watch.service")
    audit = _read("quantbox-binance-liq-audit.service")
    timer = _read("quantbox-binance-liq-audit.timer")
    watch_exec = _directives(_section(watch, "Service"), "ExecStart")[0]
    assert "perp-data binance-liq-watch" in watch_exec
    assert "Restart=on-failure" in _section(watch, "Service")
    assert "KillSignal=SIGINT" in _section(watch, "Service")
    assert _has_section(watch, "Install")
    audit_exec = _directives(_section(audit, "Service"), "ExecStart")[0]
    assert "perp-data binance-liq-audit" in audit_exec
    assert "SuccessExitStatus" not in _noncomment(_section(audit, "Service"))
    assert not _has_section(audit, "Install")
    assert "*:00,15,30,45:00 UTC" in _section(timer, "Timer")
    assert "Persistent=true" in _section(timer, "Timer")
    branch = _restart_scope_all_branch()
    assert "quantbox-binance-liq-watch.service" in branch
    assert "quantbox-binance-liq-audit.timer" in branch


def test_okx_micro_watch_is_memory_bounded_and_audited():
    watch = _read("quantbox-okx-micro-watch.service")
    audit = _read("quantbox-okx-micro-audit.service")
    timer = _read("quantbox-okx-micro-audit.timer")
    watch_service = _section(watch, "Service")
    watch_exec = _directives(watch_service, "ExecStart")[0]
    assert "perp-data okx-micro-watch" in watch_exec
    assert "--symbols BTC/USDT,ETH/USDT" in watch_exec
    assert "--bucket-seconds 5" in watch_exec
    assert "Restart=on-failure" in watch_service
    assert "KillSignal=SIGINT" in watch_service
    assert "MemoryHigh=64M" in watch_service
    assert "MemoryMax=96M" in watch_service
    assert _has_section(watch, "Install")

    audit_service = _section(audit, "Service")
    audit_exec = _directives(audit_service, "ExecStart")[0]
    assert "perp-data okx-micro-audit" in audit_exec
    assert "SuccessExitStatus" not in _noncomment(audit_service)
    assert "ReadWritePaths" not in _noncomment(audit_service)
    assert not _has_section(audit, "Install")

    calendar = _directives(_section(timer, "Timer"), "OnCalendar")
    assert calendar == ["*-*-* *:00,05,10,15,20,25,30,35,40,45,50,55:00 UTC"]
    assert "Persistent=true" in _section(timer, "Timer")

    release = _read("quantbox-release")
    branch = _restart_scope_all_branch()
    assert "enable --now quantbox-okx-micro-watch.service" in branch
    assert "enable --now quantbox-okx-micro-audit.timer" in branch
    for unit in (
        "quantbox-okx-micro-watch.service",
        "quantbox-okx-micro-audit.service",
        "quantbox-okx-micro-audit.timer",
    ):
        assert f'"{unit}"' in release[release.index("optional_migration_units"):release.index("for name in sys.argv[2:]")]
    assert "perp-data okx-micro-audit" in release[release.index("health_check()"):release.index("restore_target()")]


def test_okx_micro_universe_stream_is_isolated_and_pinned_to_the_research_universe():
    """宇宙流 = 29 个研究准入币、独立流名、独立看门狗；不得碰 BTC/ETH 的 90 日证据流。

    这条钉住三件事：① 币清单逐字符等于 `RESEARCH_ADMITTED`（unit 里保留硬编码是
    刻意的，改采集池要以 unit/bundle 变更的形式被 root 审）；② `--stream` 指向宇宙流，
    否则 29 个币会写进 BTC/ETH 的目录、共用同一份 health 与盲窗账本，一次山寨断流就会
    把 taker 执行证据的某个 UTC 日判成不完整；③ 它的 audit 只审自己的流，且发布健康
    检查不拿它当闸——它是次级证据。
    """
    from quantbox.data.crypto_universe import RESEARCH_ADMITTED
    from quantbox.data.okx_microstructure import (
        DEFAULT_STREAM_NAME,
        UNIVERSE_STREAM_NAME,
    )

    watch = _read("quantbox-okx-micro-universe-watch.service")
    audit = _read("quantbox-okx-micro-universe-audit.service")
    timer = _read("quantbox-okx-micro-universe-audit.timer")
    watch_service = _section(watch, "Service")
    watch_exec = _directives(watch_service, "ExecStart")[0]
    assert "perp-data okx-micro-watch" in watch_exec
    expected_symbols = ",".join(f"{ccy}/USDT" for ccy in sorted(RESEARCH_ADMITTED))
    assert f"--symbols {expected_symbols} " in watch_exec, (
        "宇宙流的 --symbols 必须逐字符等于排序后的 RESEARCH_ADMITTED（29 币）"
    )
    assert len(RESEARCH_ADMITTED) == 29
    tokens = watch_exec.split()
    assert tokens[tokens.index("--stream") + 1] == UNIVERSE_STREAM_NAME
    assert tokens[tokens.index("--stream") + 1] != DEFAULT_STREAM_NAME
    assert "--bucket-seconds 60" in watch_exec
    assert "Restart=on-failure" in watch_service
    assert "KillSignal=SIGINT" in watch_service
    assert "MemoryHigh=128M" in watch_service
    assert "MemoryMax=192M" in watch_service
    assert _has_section(watch, "Install")

    # BTC/ETH 执行证据流的 unit 不得被顺手改成宇宙流
    btc_exec = _directives(_section(_read("quantbox-okx-micro-watch.service"), "Service"), "ExecStart")[0]
    assert "--symbols BTC/USDT,ETH/USDT" in btc_exec
    assert "--stream" not in btc_exec, "BTC/ETH 流保持默认流名，不显式传 --stream"

    audit_service = _section(audit, "Service")
    audit_exec = _directives(audit_service, "ExecStart")[0]
    assert audit_exec.endswith(f"perp-data okx-micro-audit --stream {UNIVERSE_STREAM_NAME}")
    assert "SuccessExitStatus" not in _noncomment(audit_service)
    assert "ReadWritePaths" not in _noncomment(audit_service)
    assert not _has_section(audit, "Install")
    btc_audit_exec = _directives(_section(_read("quantbox-okx-micro-audit.service"), "Service"), "ExecStart")[0]
    assert "--stream" not in btc_audit_exec

    calendar = _directives(_section(timer, "Timer"), "OnCalendar")
    assert calendar == ["*-*-* *:00,05,10,15,20,25,30,35,40,45,50,55:00 UTC"]
    assert "Persistent=true" in _section(timer, "Timer")
    assert "Unit=quantbox-okx-micro-universe-audit.service" in _section(timer, "Timer")

    release = _read("quantbox-release")
    branch = _restart_scope_all_branch()
    assert "enable --now quantbox-okx-micro-universe-watch.service" in branch
    assert "enable --now quantbox-okx-micro-universe-audit.timer" in branch
    optional = release[
        release.index("optional_migration_units"):release.index("for name in sys.argv[2:]")
    ]
    for unit in (
        "quantbox-okx-micro-universe-watch.service",
        "quantbox-okx-micro-universe-audit.service",
        "quantbox-okx-micro-universe-audit.timer",
    ):
        assert f'"{unit}"' in optional
    health = release[release.index("health_check()"):release.index("restore_target()")]
    assert "is-active --quiet quantbox-okx-micro-universe-watch.service" in health
    # 宇宙流不得成为发布闸：只允许 is-active，不允许像 BTC/ETH 那样跑 audit 等就绪
    assert f"okx-micro-audit --stream {UNIVERSE_STREAM_NAME}" not in health
    restore = release[release.index("restore_target()"):release.index("on_deploy_exit()")]
    assert "enable --now quantbox-okx-micro-universe-watch.service" in restore
    assert "try-restart quantbox-okx-micro-universe-watch.service" in restore


def test_taker_shadow_status_is_daily_offline_and_fail_closed():
    service_text = _read("quantbox-taker-shadow-status.service")
    timer_text = _read("quantbox-taker-shadow-status.timer")
    service = _section(service_text, "Service")
    exec_start = _directives(service, "ExecStart")[0]
    assert "perp-data taker-shadow-status" in exec_start
    assert "--write-artifact" in exec_start
    assert "--summary-only" in exec_start
    assert "taker-admission" not in exec_start
    assert "SuccessExitStatus=2" in service
    assert "RestrictAddressFamilies=AF_UNIX" in service
    assert "AF_INET" not in _directives(service, "RestrictAddressFamilies")[0]
    assert "ReadWritePaths=/opt/quantbox/data /opt/quantbox/reports" in service
    assert "MemoryHigh=256M" in service
    assert "MemoryMax=384M" in service
    assert not _has_section(service_text, "Install")

    timer = _section(timer_text, "Timer")
    assert _directives(timer, "OnCalendar") == ["*-*-* 00:17:00 UTC"]
    assert "Persistent=true" in timer
    assert "Unit=quantbox-taker-shadow-status.service" in timer

    release = _read("quantbox-release")
    branch = _restart_scope_all_branch()
    assert "enable --now quantbox-taker-shadow-status.timer" in branch
    optional = release[
        release.index("optional_migration_units"):release.index("for name in sys.argv[2:]")
    ]
    for unit in (
        "quantbox-taker-shadow-status.service",
        "quantbox-taker-shadow-status.timer",
    ):
        assert f'"{unit}"' in optional
    health = release[release.index("health_check()"):release.index("restore_target()")]
    assert "is-active --quiet quantbox-taker-shadow-status.timer" in health


def test_collector_units_match_the_declared_universe():
    """三个采集 unit 的币清单 = `COLLECT_CCYS`，逐字符一致。

    unit 里保留硬编码是刻意的（改采集池要以 unit/bundle 变更的形式被 root 审），
    但硬编码 + 另一份声明清单 = 会漂移。这条测试就是那个咬合点。
    """
    from quantbox.data.crypto_universe import COLLECT_CCYS

    declared = ",".join(COLLECT_CCYS)
    for name in ("quantbox-oi-collect.service", "quantbox-rubik-stats-collect.service"):
        exec_start = _directives(_section(_read(name), "Service"), "ExecStart")[0]
        assert f"--ccys {declared}" in exec_start, f"{name} 的 --ccys 与声明宇宙不一致"
    refresh = _directives(_section(_read("quantbox-perp-refresh.service"), "Service"), "ExecStart")[0]
    expected_symbols = ",".join(f"{ccy}/USDT" for ccy in COLLECT_CCYS)
    assert f"--symbols {expected_symbols}" in refresh, "perp-refresh 的 --symbols 与声明宇宙不一致"


def test_perp_refresh_is_existing_only_and_before_brief():
    """funding/basis 日更：只续已有语料，币清单对齐 oi-collect，且早于简报。"""
    svc = _read("quantbox-perp-refresh.service")
    timer = _read("quantbox-perp-refresh.timer")
    exec_start = _directives(_section(svc, "Service"), "ExecStart")[0]
    assert "perp-data update" in exec_start
    assert "--existing-only" in exec_start
    assert "--max-pages 20" in exec_start
    oi_exec = _directives(_section(_read("quantbox-oi-collect.service"), "Service"), "ExecStart")[0]
    oi_ccys = [t for t in oi_exec.split() if t.startswith("AAVE")][0]
    for ccy in oi_ccys.split(","):
        assert f"{ccy}/USDT" in exec_start, f"perp-refresh 缺 {ccy}/USDT"
    assert "SuccessExitStatus" not in _noncomment(_section(svc, "Service"))
    assert not _has_section(svc, "Install")
    assert "ReadWritePaths=/opt/quantbox/data" in _section(svc, "Service")
    assert "OnCalendar=*-*-* 00:05:00 UTC" in _section(timer, "Timer")
    assert "Persistent=true" in _section(timer, "Timer")
    branch = _restart_scope_all_branch()
    assert "quantbox-perp-refresh.timer" in branch


def test_brief_is_ordered_after_perp_refresh_without_depending_on_it():
    """日历上的 45 分钟间隔不是排序：Persistent 补跑会让两个 timer 同批开火。

    只要 After（简报别读到续采半程的语料），不要 Requires/Wants（续采失败也必须
    照出一份标了 stale 的简报，而不是没有页面）。
    """
    brief = _read("quantbox-market-brief.service")
    after = _directives(_section(brief, "Unit"), "After")[0]
    for dep in ("quantbox-perp-refresh.service", "quantbox-oi-collect.service",
                "quantbox-rubik-stats-collect.service"):
        assert dep in after, f"简报缺少对 {dep} 的排序"
    body = _noncomment(_section(brief, "Unit"))
    assert "Requires=" not in body and "Wants=" not in body
    # After= 只在同一个 transaction 内排序，管不到部署时两次独立的 enable --now，
    # 所以 restart_scope 里 refresh 必须排在 brief 之前。
    branch = _restart_scope_all_branch()
    assert branch.index("enable --now quantbox-perp-refresh.timer") < \
        branch.index("enable --now quantbox-market-brief.timer")


def test_market_brief_is_daily_read_only_and_fail_closed():
    """简报只写 reports/，失败必须保持红色，由 timer 驱动。"""
    svc = _read("quantbox-market-brief.service")
    timer = _read("quantbox-market-brief.timer")
    exec_start = _directives(_section(svc, "Service"), "ExecStart")[0]
    assert "perp-data market-brief" in exec_start
    assert "SuccessExitStatus" not in _noncomment(_section(svc, "Service"))
    assert not _has_section(svc, "Install")
    assert "ReadWritePaths=/opt/quantbox/reports" in _section(svc, "Service")
    for granted in _directives(_section(svc, "Service"), "ReadWritePaths"):
        assert "/opt/quantbox/data" not in granted
    assert "OnCalendar=*-*-* 00:50:00 UTC" in _section(timer, "Timer")
    assert "Persistent=true" in _section(timer, "Timer")
    branch = _restart_scope_all_branch()
    assert "quantbox-market-brief.timer" in branch


def test_liquidation_collect_is_hourly_and_fail_closed():
    """实测窗约 23h：必须小时级，失败必须保持红色，universe 走 all-live。"""
    svc = _read("quantbox-liquidation-collect.service")
    timer = _read("quantbox-liquidation-collect.timer")
    exec_start = _directives(_section(svc, "Service"), "ExecStart")[0]
    assert "perp-data liquidation-update" in exec_start
    assert "--families all-live" in exec_start
    assert "SuccessExitStatus" not in _noncomment(_section(svc, "Service"))
    assert not _has_section(svc, "Install")
    assert "OnCalendar=*-*-* *:40:00 UTC" in _section(timer, "Timer")
    assert "Persistent=true" in _section(timer, "Timer")


def test_units_added_later_keep_rollback_working():
    """后加入的 unit 必须出现在 activate_units 的兼容分支里。

    否则回滚到任何早于该 unit 的可信 bundle 都会以
    "trusted unit bundle missing ..." 中止 —— 也就是"加一个 unit 就把回滚路径弄坏了"。
    """
    text = _read("quantbox-release")
    start = text.index("activate_units()")
    body = text[start:text.index("systemctl daemon-reload", start)]
    later = sorted(set(_UNITS) - _ORIGINAL_NINE)
    for unit in later:
        assert unit in body, (
            f"{unit} 晚于最初九个 unit 加入，但 activate_units 没有为它准备兼容分支；"
            "回滚到更早的 bundle 会中止"
        )


def test_paper_trading_unit_is_paper_only_bounded_and_off_the_ashare_windows():
    """M1 纸面前向测试（2026-10-22 起由服务器跑）：只跑 `v2-paper cycle`，失败保持红色，
    内存与 CPU 让位给同机采集，时刻避开 A 股窗口，部署时不立刻开火。"""
    svc_text = _read("quantbox-paper-trading.service")
    timer_text = _read("quantbox-paper-trading.timer")
    svc = _section(svc_text, "Service")
    exec_start = _directives(svc, "ExecStart")
    assert exec_start == [
        "/opt/quantbox/current/.venv/bin/python -m quantbox.cli v2-paper cycle"
    ]
    body = _noncomment(svc_text)
    for forbidden in ("--confirm", "okx_demo", "live_config", "api_key", "SuccessExitStatus"):
        assert forbidden not in body, f"纸面任务不得出现 {forbidden}"
    assert "Type=oneshot" in svc
    assert "MemoryHigh=1G" in svc
    assert "MemoryMax" not in body, "硬上限会在读取中途 OOM，留下 read_failure"
    assert "Nice=19" in svc and "IOSchedulingClass=idle" in svc
    assert _directives(svc, "ReadWritePaths") == ["/opt/quantbox/data /opt/quantbox/reports"]
    assert not _has_section(svc_text, "Install")

    timer = _section(timer_text, "Timer")
    cals = _directives(timer, "OnCalendar")
    assert cals == [
        "*-*-* 11:40:00 Asia/Shanghai",
        "*-*-* 22:40:00 Asia/Shanghai",
    ]
    assert "Persistent=false" in timer, "开机补跑会和其它 Persistent 任务同时挤占 2 GB 主机"
    assert "Unit=quantbox-paper-trading.service" in timer

    def _hhmm(c: str) -> tuple[int, int]:
        token = [t for t in c.split() if ":" in t][0]
        h, m = token.split(":")[:2]
        return int(h), int(m)

    ashare = [
        _hhmm(c)
        for name in ("quantbox-ashare-trigger.timer", "quantbox-corpus-maintenance.timer")
        for c in _directives(_section(_read(name), "Timer"), "OnCalendar")
    ]
    for slot in (_hhmm(c) for c in cals):
        for busy in ashare:
            gap = abs((slot[0] * 60 + slot[1]) - (busy[0] * 60 + busy[1]))
            assert gap >= 60, f"纸面任务 {slot} 离 A 股任务 {busy} 不到 1 小时"

    release = _read("quantbox-release")
    branch = _restart_scope_all_branch()
    assert "enable --now quantbox-paper-trading.timer" in branch
    optional = release[
        release.index("optional_migration_units"):release.index("for name in sys.argv[2:]")
    ]
    for unit in ("quantbox-paper-trading.service", "quantbox-paper-trading.timer"):
        assert f'"{unit}"' in optional, f"{unit} 不在 optional_migration_units：回滚到 a95c3ad 会中止"
    health = release[release.index("health_check()"):release.index("restore_target()")]
    assert "quantbox-paper-trading" not in health, "纸面任务不是发布闸"
    restore = release[release.index("restore_target()"):release.index("on_deploy_exit()")]
    assert "enable --now quantbox-paper-trading.timer" in restore, "回滚后 timer 不得静默停用"
