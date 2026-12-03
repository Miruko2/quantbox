from __future__ import annotations

import io

from quantbox import launcher


class _Response:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_dashboard_ready_uses_health_endpoint(monkeypatch):
    seen = []

    def _open(url, timeout):
        seen.append((url, timeout))
        return _Response()

    monkeypatch.setattr(launcher.urllib.request, "urlopen", _open)
    assert launcher.dashboard_ready("http://127.0.0.1:8321") is True
    assert seen[0][0].endswith("/api/health")


def test_trigger_daily_data_posts_to_startup_endpoint(monkeypatch):
    seen = []

    class _JsonResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _open(request, timeout):
        seen.append((request, timeout))
        return _JsonResponse(b'{"reason":"started","triggered":["snapshot-pit"]}')

    monkeypatch.setattr(launcher.urllib.request, "urlopen", _open)
    result = launcher.trigger_daily_data("http://127.0.0.1:8321")
    assert result == {"reason": "started", "triggered": ["snapshot-pit"]}
    assert seen[0][0].full_url.endswith("/api/startup-data/trigger")
    assert seen[0][0].method == "POST"


def test_main_reuses_running_dashboard(monkeypatch):
    calls = {"spawn": 0, "open": 0}
    monkeypatch.setattr(launcher, "dashboard_ready", lambda url: True)
    monkeypatch.setattr(launcher, "wait_until_ready", lambda url: True)
    monkeypatch.setattr(launcher, "trigger_daily_data", lambda url: {"reason": "complete"})
    monkeypatch.setattr(launcher, "spawn_dashboard", lambda: calls.__setitem__("spawn", 1))
    monkeypatch.setattr(
        launcher.webbrowser,
        "open",
        lambda *a, **k: calls.__setitem__("open", calls["open"] + 1),
    )
    assert launcher.main() == 0
    assert calls == {"spawn": 0, "open": 1}


def test_main_starts_missing_dashboard(monkeypatch):
    states = iter([False])
    calls = {"spawn": 0}
    monkeypatch.setattr(launcher, "dashboard_ready", lambda url: next(states))
    monkeypatch.setattr(launcher, "wait_until_ready", lambda url: True)
    monkeypatch.setattr(launcher, "trigger_daily_data", lambda url: {"reason": "started"})
    monkeypatch.setattr(launcher, "spawn_dashboard", lambda: calls.__setitem__("spawn", 1))
    monkeypatch.setattr(launcher.webbrowser, "open", lambda *a, **k: True)
    assert launcher.main() == 0
    assert calls["spawn"] == 1
