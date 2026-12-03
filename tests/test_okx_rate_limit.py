"""OKX 公共端点的请求间距与 429 重试。全离线，不联网、不真休眠。

由来：2026-08-20 生产事故——两个 rubik 采集器把 70/140 个请求背靠背打出去，
成片 429，滑窗数据（1D≈180 天 / 1H≈30 天，无官方归档）当天永久少一天。
"""

from __future__ import annotations

import urllib.error

import pytest

from quantbox.data.okx_rate_limit import (
    RUBIK_MIN_REQUEST_SPACING_S,
    Throttle,
    fetch_with_retry,
    is_rate_limited,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_throttle_enforces_spacing_between_consecutive_requests():
    """相邻请求必须被拉开到最小间距——这才是事故里缺的那一环。"""
    clock = FakeClock()
    throttle = Throttle(0.5, monotonic=clock.monotonic, sleep=clock.sleep)
    assert throttle.wait() == 0.0  # 首次不等
    assert throttle.wait() == pytest.approx(0.5)  # 紧接着的第二次被拉开
    clock.now += 10.0  # 自然过了很久
    assert throttle.wait() == 0.0
    assert clock.slept == [pytest.approx(0.5)]


def test_throttle_spans_items_not_just_windows():
    """跨币/跨周期共享同一个节流器：70 个请求至少耗 69 个间距。"""
    clock = FakeClock()
    throttle = Throttle(RUBIK_MIN_REQUEST_SPACING_S,
                        monotonic=clock.monotonic, sleep=clock.sleep)
    for _ in range(70):
        throttle.wait()
    assert len(clock.slept) == 69
    assert sum(clock.slept) == pytest.approx(69 * RUBIK_MIN_REQUEST_SPACING_S)


def test_rate_limit_detection_is_conservative():
    assert is_rate_limited(urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None))
    assert is_rate_limited(RuntimeError("HTTP Error 429: Too Many Requests"))
    assert is_rate_limited(RuntimeError("rate limit exceeded"))
    # 普通失败不许被当成限流（否则会把一次真错误重试三遍）
    assert not is_rate_limited(urllib.error.HTTPError("u", 500, "Server Error", {}, None))
    assert not is_rate_limited(ValueError("rubik OI 行含非有限或负值"))
    assert not is_rate_limited(TimeoutError("timed out"))


def test_retry_recovers_from_transient_rate_limit():
    """滑窗数据宁可退避重试，也不要"如实记红然后永久少一天"。"""
    clock = FakeClock()
    attempts = {"n": 0}

    def call():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)
        return {"code": "0", "data": [[1, 2, 3]]}

    result = fetch_with_retry(call, backoff_s=(1.0, 2.0, 4.0), sleep=clock.sleep)
    assert result["code"] == "0"
    assert attempts["n"] == 3
    assert clock.slept == [1.0, 2.0]  # 只等了前两次的退避


def test_retry_gives_up_after_bounded_backoff():
    clock = FakeClock()

    def always_limited():
        raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)

    with pytest.raises(urllib.error.HTTPError):
        fetch_with_retry(always_limited, backoff_s=(1.0, 2.0), sleep=clock.sleep)
    assert clock.slept == [1.0, 2.0]  # 有界，不会无限重试


def test_non_rate_limit_error_is_not_retried():
    clock = FakeClock()
    attempts = {"n": 0}

    def bad_data():
        attempts["n"] += 1
        raise ValueError("rubik OI 行格式异常")

    with pytest.raises(ValueError):
        fetch_with_retry(bad_data, sleep=clock.sleep)
    assert attempts["n"] == 1 and clock.slept == []


def test_collectors_wire_the_throttle_into_the_default_fetcher_only():
    """节流挂在默认取数器上；注入 fetch_json 的测试路径不受影响（否则测试要睡几十秒）。"""
    import inspect

    from quantbox.data import okx_rubik_oi, okx_rubik_stats

    for module in (okx_rubik_oi, okx_rubik_stats):
        src = inspect.getsource(module._default_fetch_json)
        assert "RUBIK_THROTTLE.wait()" in src, module.__name__
        assert "fetch_with_retry" in src, module.__name__
        # 分窗循环里的 sleep_s 保留（首次全量回看仍需要它），但不再是唯一防线
        assert "sleep_s" in inspect.getsource(module).replace(src, "")
