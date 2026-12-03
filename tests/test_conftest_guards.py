"""conftest 自身的守卫测试。

哨兵 fixture 是用来抓 v78 那类事故的（真实数据树里出现 pytest 临时路径）。
一个抓不到东西的哨兵比没有哨兵更危险——它会让人以为已经有保护。
所以这里直接验证它的判定函数能认出残留、以及工厂 fixture 确实只写隔离目录。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tests.conftest import (
    ARCHIVE_SCOPE_SUBTREES,
    GUARDED_TREES,
    REPO_ROOT,
    STRAY_GLOB,
    _archive_scope_strays,
    _in_archive_scope,
    _stray_paths,
)


class TestStraySentinel:
    def test_guards_both_real_data_trees(self):
        assert set(GUARDED_TREES) == {"data", "reports"}

    def test_pattern_targets_the_v78_incident_shape(self):
        assert STRAY_GLOB == "pytest-*"

    def test_archive_scope_matches_data_archive_module(self):
        """严重度分级的依据必须与真实归档范围一致，否则分级是假的。"""
        from quantbox.production.data_archive import IRREPLACEABLE

        globs = " ".join(g for pats in IRREPLACEABLE.values() for g in pats)
        for sub in ARCHIVE_SCOPE_SUBTREES:
            assert sub in globs, f"{sub} 不在 data_archive 的 IRREPLACEABLE 里"

    def test_archive_scope_is_currently_clean(self):
        """归档范围内必须零残留——有就意味着 data-archive 现在就会校验失败。"""
        assert _archive_scope_strays() == []

    def test_known_residue_is_outside_archive_scope(self):
        """当前已知的 data/_tmp 残留不影响备份；若哪天跑进归档范围，上一条会红。"""
        for p in _stray_paths():
            assert not _in_archive_scope(p), f"{p} 落在归档范围内"

    def test_scope_classifier(self):
        assert _in_archive_scope("data/sync/current.json")
        assert _in_archive_scope("data\\sync\\pytest-of-1")
        assert _in_archive_scope("reports/automation/x")
        assert not _in_archive_scope("data/_tmp/pytest-of-1")
        assert not _in_archive_scope("data/ashare/600000_1d.parquet")
        assert not _in_archive_scope("data/syncother/x")

    def test_detector_finds_a_planted_stray(self, tmp_path, monkeypatch):
        """把 REPO_ROOT 指到 tmp，种一个残留，确认检测函数能认出来。"""
        import tests.conftest as ct

        fake = tmp_path / "repo"
        (fake / "data" / "sync" / "pytest-basetemp-fix").mkdir(parents=True)
        (fake / "data" / "sync" / "pytest-basetemp-fix" / "junk.txt").write_text("x")
        monkeypatch.setattr(ct, "REPO_ROOT", fake)
        found = ct._stray_paths()
        assert found, "种下的残留没有被检测到——哨兵是哑的"
        assert any("pytest-basetemp-fix" in f for f in found)
        # 且必须被判为归档范围内 = 硬失败级
        assert ct._archive_scope_strays()

    def test_detector_ignores_normal_files(self, tmp_path, monkeypatch):
        import tests.conftest as ct

        fake = tmp_path / "repo"
        (fake / "data" / "ashare").mkdir(parents=True)
        (fake / "data" / "ashare" / "600000_1d.parquet").write_text("x")
        monkeypatch.setattr(ct, "REPO_ROOT", fake)
        assert ct._stray_paths() == []

    def test_repo_root_points_at_the_repo(self):
        assert (REPO_ROOT / "pytest.ini").is_file()
        assert (REPO_ROOT / "quantbox").is_dir()


class TestFactoryFixtures:
    def test_synth_ohlcv_shape_and_columns(self, synth_ohlcv):
        df = synth_ohlcv(bars=150)
        assert len(df) == 150
        assert {"open", "high", "low", "close", "volume", "amount"} <= set(df.columns)
        assert isinstance(df.index, pd.DatetimeIndex)
        assert (df["close"] > 0).all()

    def test_synth_ohlcv_is_deterministic_per_seed(self, synth_ohlcv):
        a = synth_ohlcv(seed=3)
        b = synth_ohlcv(seed=3)
        pd.testing.assert_frame_equal(a, b)
        assert not synth_ohlcv(seed=4)["close"].equals(a["close"])

    def test_synth_ohlcv_can_omit_amount(self, synth_ohlcv):
        assert "amount" not in synth_ohlcv(with_amount=False).columns

    def test_synth_ohlcv_passes_the_amount_gate(self, synth_ohlcv):
        """默认序列必须能过 min_amount=1e8，否则新测试会莫名打不出分。"""
        df = synth_ohlcv()
        amt = float(df["amount"].tail(5).mean())
        assert amt > 1e8

    def test_ashare_universe_writes_only_inside_tmp(self, ashare_universe, tmp_path):
        root, syms = ashare_universe(n=4, bars=200)
        assert len(syms) == 4
        assert root == tmp_path
        files = sorted((root / "ashare").glob("*_1d.parquet"))
        assert len(files) == 4
        for f in files:
            assert str(f).startswith(str(tmp_path)), "工厂写到了 tmp_path 之外"

    def test_ashare_universe_is_loadable_by_the_backtester(self, ashare_universe):
        from quantbox.data.store import DataStore
        from quantbox.research.screen_backtest import ScreenBacktest

        root, syms = ashare_universe(n=5, bars=260)
        bt = ScreenBacktest(store=DataStore(root=root), verbose=False)
        assert set(bt._load_universe()) == set(syms)

    def test_synth_index_is_monotonic_and_sized(self, synth_index):
        idx = synth_index(bars=300)
        assert len(idx) == 300
        assert idx["close"].is_monotonic_increasing

    @pytest.mark.parametrize("bars", [50, 400])
    def test_synth_index_respects_bars(self, synth_index, bars):
        assert len(synth_index(bars=bars)) == bars


class TestMarkersRegistered:
    @pytest.mark.slow
    def test_slow_marker_is_registered(self):
        """标记未注册会产生 PytestUnknownMarkWarning；这里顺带占用一次。"""
        assert True

    def test_markers_declared_in_conftest(self):
        src = Path(__file__).with_name("conftest.py").read_text("utf-8")
        for marker in ("slow:", "network:", "requires_node:"):
            assert marker in src


class TestOutboundNetworkIsBlocked:
    """出站拦截器自身的测试。

    这个守卫必须先被证明"真的会拦"，否则它只是一份看起来很安全的注释 ——
    本轮就真踩到了两次：
    1. 加完拦截器跑已知会连 OKX 的那个测试, 21 passed 且**零出站记录**,
       当时无法区分"拦住后优雅降级"和"根本没拦"；
    2. 第一版这些测试写成 `from tests.conftest import BlockedNetworkError`,
       结果 3 个同时红 —— pytest 把 conftest 作为顶层模块 `conftest` 导入,
       而 `tests.conftest` 是**另一份独立副本**(tests/ 是 PEP 420 命名空间包),
       全局变量互不相通, 断言的是幻影。改用 `outbound_network_gate` fixture。
    """

    def test_non_loopback_connect_is_blocked(self, outbound_network_gate):
        import socket

        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(outbound_network_gate.error_type) as ei:
                s.connect(("93.184.216.34", 80))  # 固定 IP, 不做 DNS
            assert "禁止出站连接" in str(ei.value)
            assert "93.184.216.34:80" in str(ei.value)
        finally:
            s.close()

    def test_blocked_error_is_an_oserror(self, outbound_network_gate):
        """刻意继承 OSError: 与真实断网同形, 生产代码的降级分支才会照常走。

        如果换成自定义 Exception, "该优雅降级的测试"会因为异常类型不匹配而红,
        那就是为了密闭性篡改被测语义。
        """
        assert issubclass(outbound_network_gate.error_type, OSError)

    def test_create_connection_is_also_blocked(self, outbound_network_gate):
        """urllib3 / requests / ccxt 走的是 socket.create_connection, 内部调 connect。"""
        import socket

        with pytest.raises(outbound_network_gate.error_type):
            socket.create_connection(("93.184.216.34", 80), timeout=1)

    def test_attempt_is_recorded_even_when_swallowed(self, outbound_network_gate):
        """拦截**同时**记录。

        因为异常是 OSError 同形, 生产代码的 `except Exception` 会把它吞掉并优雅降级 ——
        那样测试照常绿, 我们就学不到"这个测试其实在联网"。所以记录是必需的:
        会话末尾会按测试列出所有出站尝试, 包括被降级吞掉的。
        """
        import socket

        try:
            socket.create_connection(("93.184.216.34", 81), timeout=1)
        except OSError:
            pass  # 模拟生产代码的降级分支
        mine = outbound_network_gate.attempts.get(
            "tests/test_conftest_guards.py::TestOutboundNetworkIsBlocked"
            "::test_attempt_is_recorded_even_when_swallowed"
        )
        assert mine and "93.184.216.34:81" in mine, (
            f"尝试未被记录, 实得 {mine!r}"
        )

    def test_loopback_is_allowed(self, outbound_network_gate):
        """环回必须放行: 多进程、本地服务、TestClient 都可能用到, 拦了会误伤。"""
        import socket

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            cli.settimeout(2)
            cli.connect(("127.0.0.1", port))  # 不应抛
        except outbound_network_gate.error_type:  # pragma: no cover
            pytest.fail("环回连接被误拦了")
        finally:
            cli.close()
            srv.close()

    @pytest.mark.network
    def test_marker_opens_the_gate(self, outbound_network_gate):
        """标了 network 的测试放行 —— 断言"闸门开了"本身, 不真发起连接。

        真去连外网会让这条测试在断网时红, 而 network 标记的约定正是
        "断网时 skip 而非失败"。所以只验证开关状态。
        """
        assert outbound_network_gate.allowed is True

    def test_gate_is_closed_without_marker(self, outbound_network_gate):
        assert outbound_network_gate.allowed is False


class TestLocalProxyHoleIsClosed:
    """本地代理会绕过环回放行 —— 这是本轮真正骗过守卫的那个洞。

    本机 `getproxies()` 实测返回 `http://127.0.0.1:10808`，而
    `quantbox/data/crypto.py:25` 的 `_system_proxies()` 正是读它，
    `make_exchange` / `okx_perp` / `broker` / `okx_ws` 四处都会带上。
    于是 ccxt 连的是 `127.0.0.1:10808`——环回、放行、既不拦也不记录。

    加完拦截器后第一次全量跑, OKX 一次都没出现在出站清单里, 看着像"没有测试联网"；
    而在此之前那个测试真的因为 `www.okx.com` 读超时红过。两件事只能同时为真:
    流量走了本地代理。所以未放行时必须把代理探测一起中和掉。
    """

    def test_getproxies_is_neutralised_when_not_marked(self):
        import urllib.request

        assert urllib.request.getproxies() == {}, (
            "未标 network 时仍探测到代理, 外网流量会经本地代理绕过拦截"
        )

    def test_project_proxy_helper_sees_no_proxy(self):
        """直接验被测代码的那个入口, 而不只是标准库。"""
        from quantbox.data.crypto import _system_proxies

        assert _system_proxies() == {}

    @pytest.mark.network
    def test_real_proxy_restored_for_marked_tests(self):
        """标了 network 的测试要拿回真代理 —— 部分数据源本来就得靠它才能通。

        只断言"探测行为恢复"，不断言具体取值：别的机器上可能本来就没配代理。
        """
        import urllib.request

        from quantbox.data.crypto import _system_proxies

        probed = urllib.request.getproxies()
        assert isinstance(probed, dict)
        # 有配代理时 _system_proxies 应当能看到; 没配则两边都为空, 也自洽
        assert (probed == {}) == (_system_proxies() == {})
