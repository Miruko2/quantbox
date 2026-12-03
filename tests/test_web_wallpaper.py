"""背景壁纸端点（quantbox/web/wallpaper.py）。

全部用假 session 和假时钟，不发生真实出站连接。wallpaper 模块的别名是 `wp`：
tests/test_web_router_split.py 会把 `setattr(web|app_mod|webapp|mod, "X")` 都当成 app 模块的
patch 目标去核对，给 wallpaper 模块用那几个名字会让它误报。
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone

import pytest
import requests
from fastapi import HTTPException
from requests.structures import CaseInsensitiveDict

from quantbox.web import wallpaper as wp

NOW = datetime(2026, 10, 28, 4, 0, tzinfo=timezone.utc)  # 北京时间 2026-10-28 12:00
DAY = "20261028"
ALCY = "https://t.alcy.cc/pc"
MWM = "https://t.mwm.moe/pc"


def make_image(mime: str = "image/webp", size: int = 12 * 1024) -> bytes:
    head = {
        "image/webp": b"RIFF\x00\x00\x00\x00WEBP",
        "image/jpeg": b"\xff\xd8\xff\xe0",
        "image/png": b"\x89PNG\r\n\x1a\n",
    }[mime]
    return head + b"\x00" * (size - len(head))


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class FakeResp:
    def __init__(self, status=200, headers=None, body=b"", *, chunk=4096, tick=0.0, clock=None):
        self.status_code = status
        self.headers = CaseInsensitiveDict(headers or {})
        self._body = body
        self._chunk = chunk
        self._tick = tick
        self._clock = clock
        self.consumed = 0
        self.closed = False

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._body), self._chunk):
            if self._clock is not None and self._tick:
                self._clock.advance(self._tick)
            piece = self._body[i:i + self._chunk]
            self.consumed += len(piece)
            yield piece

    def close(self):
        self.closed = True


class FakeSession:
    """按 URL 返回预设响应；没登记的 URL 抛 ConnectionError。"""

    def __init__(self, routes: dict) -> None:
        self.routes = routes
        self.calls: list[tuple[str, dict]] = []
        self.responses: list[FakeResp] = []
        self.closed = False

    def get(self, url, **kw):
        self.calls.append((url, kw))
        make = self.routes.get(url)
        if make is None:
            raise requests.ConnectionError(f"no route for {url}")
        resp = make()
        self.responses.append(resp)
        return resp

    def close(self):
        self.closed = True

    @property
    def urls(self) -> list[str]:
        return [u for u, _ in self.calls]


def image_resp(mime="image/webp", body=None, *, ctype=None, **kw):
    data = body if body is not None else make_image(mime)
    return lambda: FakeResp(200, {"Content-Type": ctype or mime,
                                  "Content-Length": str(len(data))}, data, **kw)


def redirect(location):
    return lambda: FakeResp(302, {"Location": location})


def call(tmp_path, session, *, kind="pc", slot=0, now=NOW, clock=None, monkeypatch=None):
    if clock is not None:
        monkeypatch.setattr(wp, "_MONOTONIC", clock)
    return wp.wallpaper_response(kind, slot, cache_root=tmp_path, now=now,
                                 session_factory=lambda: session)


@pytest.fixture(autouse=True)
def _clean_state():
    wp._NEG_CACHE.clear()
    wp._KEY_LOCKS.clear()
    yield
    wp._NEG_CACHE.clear()
    wp._KEY_LOCKS.clear()


class TestValidation:
    @pytest.mark.parametrize("kind", ["", "PC", "phone", None])
    def test_bad_kind_is_400(self, tmp_path, kind):
        with pytest.raises(HTTPException) as exc:
            wp.wallpaper_response(kind, 0, cache_root=tmp_path, now=NOW,
                                  session_factory=lambda: FakeSession({}))
        assert exc.value.status_code == 400

    @pytest.mark.parametrize("slot", [-1, 4, 99, True])
    def test_slot_out_of_range_is_400(self, tmp_path, slot):
        with pytest.raises(HTTPException) as exc:
            wp.wallpaper_response("pc", slot, cache_root=tmp_path, now=NOW,
                                  session_factory=lambda: FakeSession({}))
        assert exc.value.status_code == 400


class TestFetchAndCache:
    def test_success_is_written_to_disk_and_typed_by_magic(self, tmp_path):
        session = FakeSession({ALCY: image_resp("image/webp", ctype="image/jpeg")})
        resp = call(tmp_path, session)
        assert resp.status_code == 200
        assert resp.media_type == "image/webp"
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert "etag" not in resp.headers and "last-modified" not in resp.headers
        cached = tmp_path / DAY / "pc-0.webp"
        assert cached.read_bytes() == resp.body
        assert session.closed and all(r.closed for r in session.responses)

    def test_one_fetch_per_key_and_slots_fetch_separately(self, tmp_path):
        session = FakeSession({ALCY: image_resp()})
        first = call(tmp_path, session, slot=0)
        again = call(tmp_path, session, slot=0)
        assert first.body == again.body
        assert len(session.calls) == 1
        call(tmp_path, session, slot=1)
        assert len(session.calls) == 2
        assert (tmp_path / DAY / "pc-1.webp").exists()

    def test_relative_location_is_followed(self, tmp_path):
        target = "https://t.alcy.cc/pic/pc/20261028-abc.webp"
        session = FakeSession({ALCY: redirect("/pic/pc/20261028-abc.webp"),
                               target: image_resp()})
        assert call(tmp_path, session).status_code == 200
        assert session.urls == [ALCY, target]

    @pytest.mark.parametrize("location", [
        "https://evil.example.com/x.webp",
        "http://t.alcy.cc/x.webp",
        "https://t.alcy.cc:8443/x.webp",
        "https://user:pw@t.alcy.cc/x.webp",
    ])
    def test_redirect_outside_the_allowed_targets_is_rejected(self, tmp_path, location):
        session = FakeSession({ALCY: redirect(location), MWM: redirect(location)})
        resp = call(tmp_path, session)
        assert resp.status_code == 204
        assert location not in session.urls
        assert session.urls == [ALCY, MWM, ALCY]

    def test_more_than_three_redirects_is_rejected(self, tmp_path):
        hops = {f"https://t.alcy.cc/h{i}": redirect(f"/h{i + 1}") for i in range(10)}
        session = FakeSession({ALCY: redirect("/h0"), MWM: lambda: FakeResp(500), **hops})
        resp = call(tmp_path, session)
        assert resp.status_code == 204
        assert "https://t.alcy.cc/h3" not in session.urls

    def test_declared_length_over_limit_is_skipped_without_reading(self, tmp_path):
        big = make_image(size=wp.MAX_BYTES + 1)
        session = FakeSession({ALCY: image_resp(body=big), MWM: image_resp("image/png")})
        resp = call(tmp_path, session)
        assert resp.status_code == 200 and resp.media_type == "image/png"
        assert session.responses[0].consumed == 0

    def test_streamed_body_over_limit_is_cut_off(self, tmp_path):
        big = make_image(size=wp.MAX_BYTES + 200 * 1024)
        lying = lambda: FakeResp(200, {"Content-Type": "image/webp"}, big, chunk=64 * 1024)  # noqa: E731
        session = FakeSession({ALCY: lying, MWM: image_resp("image/jpeg")})
        resp = call(tmp_path, session)
        assert resp.status_code == 200 and resp.media_type == "image/jpeg"
        first = session.responses[0]
        assert first.closed and wp.MAX_BYTES < first.consumed < len(big)

    @pytest.mark.parametrize("bad", [
        image_resp(ctype="text/html"),
        image_resp(body=b"<html>" + b"x" * 20000, ctype="image/webp"),
        image_resp(body=make_image(size=2000)),
    ])
    def test_wrong_type_magic_or_too_small_is_rejected(self, tmp_path, bad):
        session = FakeSession({ALCY: bad, MWM: image_resp("image/png")})
        resp = call(tmp_path, session)
        assert resp.status_code == 200 and resp.media_type == "image/png"
        assert session.urls == [ALCY, MWM]

    def test_request_headers_are_fixed(self, tmp_path):
        session = FakeSession({ALCY: image_resp()})
        call(tmp_path, session)
        (_, kw), = session.calls
        assert kw["headers"]["User-Agent"] == "quantbox-dashboard/1 (+wallpaper)"
        assert kw["headers"]["Accept"] == "image/webp,image/jpeg,image/png"
        assert kw["allow_redirects"] is False and kw["stream"] is True
        connect, read = kw["timeout"]
        assert connect <= 4 and read <= 8


class TestTimeBudgets:
    def test_slow_attempt_moves_on_to_the_next_source(self, tmp_path, monkeypatch):
        clock = FakeClock()
        session = FakeSession({ALCY: image_resp(tick=6.0, clock=clock), MWM: image_resp("image/jpeg")})
        resp = call(tmp_path, session, clock=clock, monkeypatch=monkeypatch)
        assert resp.status_code == 200 and resp.media_type == "image/jpeg"
        assert session.urls == [ALCY, MWM]

    def test_total_budget_gives_204_no_store(self, tmp_path, monkeypatch):
        clock = FakeClock()
        session = FakeSession({ALCY: image_resp(tick=6.0, clock=clock),
                               MWM: image_resp(tick=6.0, clock=clock)})
        resp = call(tmp_path, session, clock=clock, monkeypatch=monkeypatch)
        assert resp.status_code == 204
        assert resp.body == b""
        assert resp.headers["cache-control"] == "no-store"
        assert resp.headers["x-qb-wallpaper"] == "unavailable"
        assert session.urls == [ALCY, MWM], "合计超时后不再尝试第三个来源"

    def test_timeouts_shrink_to_the_remaining_budget(self, tmp_path, monkeypatch):
        clock = FakeClock()
        session = FakeSession({ALCY: image_resp(tick=6.0, clock=clock),
                               MWM: image_resp(tick=6.0, clock=clock)})
        call(tmp_path, session, clock=clock, monkeypatch=monkeypatch)
        connect, read = session.calls[1][1]["timeout"]
        assert connect == 4 and read == 8
        assert all(c <= 4 and r <= 8 for _, kw in session.calls for c, r in [kw["timeout"]])


class TestNegativeCacheAndLocks:
    def test_failure_is_remembered_for_ten_minutes(self, tmp_path, monkeypatch):
        clock = FakeClock()
        session = FakeSession({})
        assert call(tmp_path, session, clock=clock, monkeypatch=monkeypatch).status_code == 204
        assert len(session.calls) == 3
        clock.advance(wp.NEG_CACHE_S - 1)
        assert call(tmp_path, session, clock=clock, monkeypatch=monkeypatch).status_code == 204
        assert len(session.calls) == 3, "负缓存期间不联网"
        clock.advance(2)
        session.routes[ALCY] = image_resp()
        assert call(tmp_path, session, clock=clock, monkeypatch=monkeypatch).status_code == 200
        assert len(session.calls) == 4

    def test_lock_wait_timeout_is_204_and_not_negative_cached(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wp, "LOCK_WAIT_S", 0.05)
        lock = wp._key_lock((DAY, "pc", 0))
        session = FakeSession({ALCY: image_resp()})
        assert lock.acquire()
        try:
            resp = call(tmp_path, session)
        finally:
            lock.release()
        assert resp.status_code == 204 and resp.headers["cache-control"] == "no-store"
        assert session.calls == []
        assert (DAY, "pc", 0) not in wp._NEG_CACHE
        assert call(tmp_path, session).status_code == 200

    def test_concurrent_requests_fetch_once(self, tmp_path):
        gate = threading.Event()

        def slow():
            gate.wait(2)
            return image_resp()()

        session = FakeSession({ALCY: slow})
        results: list = []
        threads = [threading.Thread(target=lambda: results.append(call(tmp_path, session)))
                   for _ in range(3)]
        for t in threads:
            t.start()
        gate.set()
        for t in threads:
            t.join(5)
        assert [r.status_code for r in results] == [200, 200, 200]
        assert len(session.calls) == 1


class TestDiskCache:
    def test_corrupt_cache_file_is_deleted_and_refetched(self, tmp_path):
        day_dir = tmp_path / DAY
        day_dir.mkdir()
        (day_dir / "pc-0.webp").write_bytes(b"not an image" * 2000)
        session = FakeSession({ALCY: image_resp("image/png")})
        resp = call(tmp_path, session)
        assert resp.status_code == 200 and resp.media_type == "image/png"
        assert not (day_dir / "pc-0.webp").exists()
        assert (day_dir / "pc-0.png").exists()
        assert len(session.calls) == 1

    def test_write_failure_still_returns_the_image_without_caching(self, tmp_path):
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        session = FakeSession({ALCY: image_resp()})
        resp = wp.wallpaper_response("pc", 0, cache_root=blocker, now=NOW,
                                     session_factory=lambda: session)
        assert resp.status_code == 200
        assert resp.headers["cache-control"] == "no-store"
        assert resp.media_type == "image/webp"

    def test_only_today_and_yesterday_are_kept(self, tmp_path):
        for name in ("20261025", "20261026", "20261027", "notes"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "pc-0.webp").write_bytes(b"x")
        call(tmp_path, FakeSession({ALCY: image_resp()}))
        assert sorted(p.name for p in tmp_path.iterdir()) == ["20261027", DAY, "notes"]


class TestCacheHeaders:
    @pytest.mark.parametrize("now,expected", [
        (datetime(2026, 10, 28, 15, 0, tzinfo=timezone.utc), 3600),     # 北京 23:00
        (datetime(2026, 10, 28, 4, 0, tzinfo=timezone.utc), 12 * 3600),  # 北京 12:00
        (datetime(2026, 10, 28, 15, 59, tzinfo=timezone.utc), 300),     # 北京 23:59 → 夹到 300
        (datetime(2026, 10, 27, 16, 0, tzinfo=timezone.utc), 86400),    # 北京 00:00
    ])
    def test_max_age_runs_to_beijing_midnight(self, now, expected):
        assert wp.max_age_seconds(now) == expected

    def test_response_carries_the_max_age(self, tmp_path):
        now = datetime(2026, 10, 28, 15, 0, tzinfo=timezone.utc)
        resp = call(tmp_path, FakeSession({ALCY: image_resp()}), now=now)
        assert resp.headers["cache-control"] == "private, max-age=3600"

    def test_beijing_date_picks_the_cache_directory(self, tmp_path):
        late_utc = datetime(2026, 10, 28, 17, 0, tzinfo=timezone.utc)  # 北京 10-29 01:00
        call(tmp_path, FakeSession({ALCY: image_resp()}), now=late_utc)
        assert (tmp_path / "20261029" / "pc-0.webp").exists()

    def test_cache_lives_under_logs_only(self):
        from quantbox.paths import DATA_DIR, LOGS_DIR, REPORTS_DIR
        from quantbox.web import app as web

        path = wp.cache_dir(web.LOG_DIR)
        assert path.parent == web.LOG_DIR == LOGS_DIR
        for other in (DATA_DIR, REPORTS_DIR):
            assert other not in path.parents and path != other
