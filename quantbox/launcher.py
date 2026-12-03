"""Windows 双击启动器：单实例启动 Dashboard，等待健康后打开浏览器。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

from quantbox.paths import LOGS_DIR, ROOT

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8321


def dashboard_url(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> str:
    return f"http://{host}:{port}"


def dashboard_ready(url: str, *, timeout_s: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=timeout_s) as response:
            return 200 <= int(response.status) < 300
    except Exception:  # noqa: BLE001 本地服务未启动/启动中均返回 False
        return False


def trigger_daily_data(url: str, *, timeout_s: float = 10.0) -> dict | None:
    """让启动器直接触发每日数据准备；失败不阻止用户打开面板。"""
    request = urllib.request.Request(
        f"{url}/api/startup-data/trigger",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = json.load(response)
            return payload if isinstance(payload, dict) else None
    except Exception:  # noqa: BLE001 网页仍会轮询补跑，不能因一次本地HTTP失败挡住面板
        return None


def spawn_dashboard(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    python_exe: str | None = None,
) -> subprocess.Popen:
    """后台启动 Dashboard；Windows 隐藏控制台，日志写入 logs/dashboard.log。"""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "dashboard.log"
    executable = python_exe or sys.executable
    cmd = [
        executable,
        "-m",
        "quantbox.cli",
        "dashboard",
        "--host",
        host,
        "--port",
        str(port),
    ]
    kwargs: dict = {
        "cwd": str(ROOT),
        "stdin": subprocess.DEVNULL,
        "stdout": None,
        "stderr": None,
        "close_fds": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )
    else:
        kwargs["start_new_session"] = True
    log_handle = open(log_path, "a", encoding="utf-8")  # noqa: SIM115 子进程继承后立即关父进程句柄
    kwargs["stdout"] = log_handle
    kwargs["stderr"] = subprocess.STDOUT
    try:
        return subprocess.Popen(cmd, **kwargs)
    finally:
        log_handle.close()


def wait_until_ready(url: str, *, timeout_s: float = 30.0, interval_s: float = 0.5) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if dashboard_ready(url):
            return True
        time.sleep(interval_s)
    return False


def main() -> int:
    url = dashboard_url()
    if not dashboard_ready(url):
        spawn_dashboard()
    if not wait_until_ready(url):
        print(f"QuantBox dashboard failed to start. See: {Path(LOGS_DIR) / 'dashboard.log'}")
        return 1
    daily = trigger_daily_data(url)
    if daily is not None:
        print(f"Daily data: {daily.get('reason', '-')}")
    webbrowser.open(url, new=2)
    print(f"QuantBox ready: {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
