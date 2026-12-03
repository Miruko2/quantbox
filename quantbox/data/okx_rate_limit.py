"""OKX 公共端点的请求间距与 429 重试（2026-08-20 生产事故的处置）。

事故实测：`quantbox-oi-collect` 与 `quantbox-rubik-stats-collect` 自上线起每天
`exit 2`，日志里成片 `HTTPError: HTTP Error 429: Too Many Requests`，
`rubik_oi/` 只落了 5 个币（应 35）、`rubik_long_short/` 26 个。

根因不是 IP 被封：同一端点单发三次、间隔 1 秒，全部 HTTP 200 / 180 行。是
采集器自己把自己限流了——两个模块的 `sleep_s` **只作用在单币的分窗之间**，
而增量刷新每币每周期只有一个窗，于是 OI 的 70 个请求（35 币 × 2 周期）与
stats 的 140 个请求（35 币 × 2 kind × 2 周期）**背靠背零间隔**打出去，
实测 4 秒打完并被拒。

因此节流必须落在**请求这一层**，而不是"窗与窗之间"：本模块的 `Throttle` 用
单调钟保证相邻请求的最小间距，跨币、跨周期、跨 kind 一律生效。

为什么还要重试：rubik 是滑动保留期数据（1D≈180 天 / 1H≈30 天），OKX 无官方
归档，**当天没采到就是永久少一天**。所以对确认的限流做有界退避重试，比"如实
记红然后丢一天"更符合这类数据的性质。判据刻意保守（只认明确的限流信号），
误判的代价是把一次真错误重试三遍、拖慢一轮。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

# 实测口径：0.25s（unit 传的 --sleep）在 70~140 个连续请求下必被 429；
# 单发间隔 1s 稳定 200。取 0.5s 作为**请求级**最小间距的下限：
# OI 70 个请求约 35s、stats 140 个约 70s，都远在 timer 的日频窗口内。
RUBIK_MIN_REQUEST_SPACING_S = 0.5
# 有界退避：命中限流后等 1/2/4 秒各重试一次，仍失败才抛。
RATE_LIMIT_BACKOFF_S: tuple[float, ...] = (1.0, 2.0, 4.0)
_RATE_LIMIT_MARKERS = (
    "429", "too many requests", "rate limit", "requests too frequent",
)


def is_rate_limited(exc: BaseException) -> bool:
    """是否为**确认的**限流。判据保守：只认明确信号，不把普通失败当限流。"""
    code = getattr(exc, "code", None)  # urllib.error.HTTPError.code
    if code == 429:
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _RATE_LIMIT_MARKERS)


class Throttle:
    """保证相邻调用之间至少间隔 `spacing_s`（单调钟，跨调用者共享一个实例）。"""

    def __init__(self, spacing_s: float, *, monotonic: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.spacing_s = float(spacing_s)
        self._monotonic = monotonic
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> float:
        """必要时休眠；返回实际休眠秒数（便于测试与日志）。"""
        now = self._monotonic()
        slept = 0.0
        if self._last is not None:
            remaining = self.spacing_s - (now - self._last)
            if remaining > 0:
                self._sleep(remaining)
                slept = remaining
                now = self._monotonic()
        self._last = now
        return slept


def fetch_with_retry(
    call: Callable[[], Any],
    *,
    backoff_s: tuple[float, ...] = RATE_LIMIT_BACKOFF_S,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """执行 `call`；**仅**在确认限流时按 `backoff_s` 退避重试，其余错误立即抛。"""
    last_exc: BaseException | None = None
    for attempt in range(len(backoff_s) + 1):
        try:
            return call()
        except Exception as exc:
            if not is_rate_limited(exc) or attempt == len(backoff_s):
                raise
            last_exc = exc
            sleep(backoff_s[attempt])
    raise AssertionError(f"unreachable: {last_exc!r}")  # pragma: no cover


# 两个 rubik 采集器共用同一个节流器：它们的 timer 相隔 10 分钟，但手工同时跑
# 或将来合并编排时，共享实例才能真正限住总速率。
RUBIK_THROTTLE = Throttle(RUBIK_MIN_REQUEST_SPACING_S)


__all__ = [
    "RATE_LIMIT_BACKOFF_S",
    "RUBIK_MIN_REQUEST_SPACING_S",
    "RUBIK_THROTTLE",
    "Throttle",
    "fetch_with_retry",
    "is_rate_limited",
]
