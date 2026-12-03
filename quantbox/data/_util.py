"""数据源公共工具: 带硬超时的外呼封装。"""

from __future__ import annotations

import threading

from quantbox.config import get_config

# E2: 默认超时收敛到 config.py, 支持 quantbox_config.json 覆盖
DEFAULT_TIMEOUT_S = get_config().data_source.default_timeout_s


def call_with_timeout(fn, /, *args, timeout: float = DEFAULT_TIMEOUT_S, **kwargs):
    """在daemon线程里调用外部接口并强制超时。

    坏代理下requests/akshare内部重试可能挂几分钟, daemon线程保证不阻塞进程退出。
    """
    box: dict = {}

    def runner() -> None:
        try:
            box["result"] = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 异常传回主线程统一抛出
            box["error"] = exc

    t = threading.Thread(target=runner, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"{getattr(fn, '__name__', fn)} 超时({timeout}s)")
    if "error" in box:
        raise box["error"]
    return box.get("result")
