"""共享测试基建。

## 为什么有这个文件

127 个测试文件、30k 行，此前没有 conftest.py。重复最多的是构造合成行情
（`bdate_range` 72 处 / 26 文件，`to_parquet` 58 处 / 18 文件）和打桩指数
（`fetch_index_daily` 27 处 / 9 文件）。

**刻意不做的事**：不去批量改写既有 127 个测试文件。那是一次大范围、无功能收益、
却有真实回归风险的改动。这里提供的工厂 fixture 面向**新增测试**；旧测试自带的
构造逻辑继续用，两者共存没有害处。

## 真正值钩子的那一条

v78 记录过一次真实事故：历史上手工把 `--basetemp` 指到真实数据目录，在
`data/sync/` 下留下 212 个 `pytest-basetemp-fix/` / `pytest-progress-audit/`
残留文件，其中一个还是符号链接，导致第一次打不可重建数据归档时校验直接失败。
`pytest.ini` 后来把 basetemp 钉死在 `.pytest_tmp`，但**没有任何东西会在这类事故
再次发生时报警**。本文件补上这个哨兵：会话结束时检查真实 `data/` 与 `reports/`
树下有没有新出现 `pytest-*` 路径段，有就让整轮测试失败。

它不阻止测试写自己的 tmp_path，只阻止写进真实数据树。
"""

from __future__ import annotations

import shutil
import socket
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
# 只看这两棵真实数据树；其余目录测试本来就不该碰。
GUARDED_TREES = ("data", "reports")
# v78 事故的特征：路径里出现 pytest 自己造的目录名。
STRAY_GLOB = "pytest-*"

# 归档范围内的子树。v78 真正的损失就发生在这里：`data/sync` 下一个 pytest 残留
# 符号链接让不可重建数据归档的逐文件校验直接失败。这些位置出现残留 = 硬失败。
# 清单与 quantbox/production/data_archive.py 的 IRREPLACEABLE 对齐。
ARCHIVE_SCOPE_SUBTREES = (
    "data/pit",
    "data/events",
    "data/sync",
    "data/calendar",
    "data/ledger",
    "data/crypto_perp",
    "reports/automation",
    "reports/experiments",
)


# ---------------------------------------------------------------- markers


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-network",
        action="store_true",
        default=False,
        help="放行并执行标了 network 的测试（对活数据源做契约校验，慢且依赖外网）",
    )


def pytest_configure(config: pytest.Config) -> None:
    """注册自定义标记，避免 PytestUnknownMarkWarning，并支持快子集。

    用法：`pytest -m "not slow"` 跑快子集；默认已跳过 network 测试，
    要跑活数据源校验用 `pytest --run-network`。
    """
    config.addinivalue_line("markers", "slow: 耗时较久（跑真实池 / 起子进程）")
    config.addinivalue_line("markers", "network: 需要联网；断网时应 skip 而非失败")
    config.addinivalue_line("markers", "requires_node: 需要 node 可执行文件")


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    """默认跳过 network 测试。

    这些测试（`test_data_contracts.py` 整个模块）是对**活数据源**做 schema 契约校验，
    实测会连 `public-api.baostock.com` 与东财/腾讯/新浪四源回退链。它们本身写得没问题
    ——被拦时会按自己的条件优雅 skip（"baostock 登录失败(网络不可用)"）。
    但默认执行它们意味着：每次跑测试都在拨外网，慢、且网络抖动时红得像代码坏了。

    活数据源校验有专门的生产入口 `quantbox.cli data-contract-check`（还有独立的
    runner 与历史记录），不该由单元测试套件兼任。所以默认跳过，
    要跑就显式 `--run-network`。
    """
    if config.getoption("--run-network"):
        return
    skip = pytest.mark.skip(reason="默认跳过联网测试；用 --run-network 执行")
    for item in items:
        if item.get_closest_marker("network"):
            item.add_marker(skip)


# --------------------------------------------------------- outbound network

# 出站连接默认拦截，只有标了 `network` 的测试放行。
#
# ## 为什么需要这个
#
# `network` 标记此前注册了却**零使用**，而套件里确实有测试会真连 www.okx.com。
# 实测链路：`test_perp_state.py::test_idempotent_buy_skips_already_filled_intent`
# 已经注入了 FakeOkx，broker 是假的——但 `LiveRunner.__init__`
# (`quantbox/live/runner.py:112`) 只有满足
# `futures and broker_ex is not None and hasattr(broker_ex, "fetch_ohlcv")`
# 才复用 broker 的交易所；该测试没传 `futures=True`，于是落到 `else` 分支
# 自己 `crypto.make_exchange()` 建了个真 ccxt 客户端去取 K 线。
# **假交易所挡住了下单，没挡住取数。**
#
# 这在别的项目里只是"偶尔 flaky"，在这套系统里更严重：
#   * 失败长得像代码坏了（超时栈里全是 urllib3/ccxt），排查方向会被带偏；
#   * 反过来更糟——**联网时全绿会掩盖离线路径已经坏了**。这套系统本来就有
#     "服务器抓数 / 本地只读快照"两态设计（`/api/public-data-status` 在区分
#     `context: server|local`），离线交付也是真实场景
#     （`deploy/windows/prepare_offline_release.*`）。
#
# ## 抛什么异常：刻意选 OSError 子类
#
# 抛 OSError 才**逼真地等于断网**：生产代码里那些 `except Exception` / `except OSError`
# 降级分支会照常走，于是"该优雅降级的测试"仍然通过，我们不会为了密闭性而
# 篡改被测语义。代价是隐式联网可能被降级掩盖，所以**同时记录每一次尝试**，
# 会话末尾汇总打印。拦截 + 汇报，而不是二选一。
#
# 放行环回地址：多进程、本地服务、TestClient 都可能用到，拦了会误伤。

_NET_ALLOWED = False
_NET_CURRENT = ""
_NET_ATTEMPTS: dict[str, set[str]] = {}
_NET_PATHS: dict[str, set[str]] = {}
_NET_MARKED: set[str] = set()
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "0.0.0.0", ""})


class BlockedNetworkError(OSError):
    """测试期出站连接被拦截。故意继承 OSError = 与真实断网同形。"""


def _is_loopback(address: object) -> bool:
    if isinstance(address, str):  # AF_UNIX / 命名管道
        return True
    if isinstance(address, (tuple, list)) and address:
        host = str(address[0])
        return host in _LOOPBACK_HOSTS or host.startswith("127.")
    return False


def _describe(address: object) -> str:
    if isinstance(address, (tuple, list)) and len(address) >= 2:
        return f"{address[0]}:{address[1]}"
    return str(address)


def _project_frames(limit: int = 6) -> list[str]:
    """只保留本仓库的调用帧。

    光说"某个测试联网了"不够用——被降级吞掉时连异常都看不到。带上项目内的调用路径，
    才能一眼看出是哪条代码路径伸出去的。本轮排查 `test_ml_harness` 时正是缺这个：
    该测试已经打桩了 `_natural_end`（作者注释写着"避免联网拉指数"），
    但还有**第二条**他不知道的路径，只凭地址列表无从下手。
    """
    frames: list[str] = []
    repo_prefix = REPO_ROOT.as_posix().rstrip("/") + "/"
    for f in traceback.extract_stack():
        norm = f.filename.replace("\\", "/")
        if "/quantbox/" in norm or "/tests/" in norm:
            if "conftest.py" in norm:
                continue
            rel = norm[len(repo_prefix):] if norm.startswith(repo_prefix) else norm
            frames.append(f"{rel}:{f.lineno} in {f.name}")
    return frames[-limit:]


@pytest.fixture(scope="session", autouse=True)
def _block_outbound_network():
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getproxies = urllib.request.getproxies

    def _guarded_getproxies():
        """未放行时对外声称"没有代理"。

        ## 为什么必须连代理一起管
        环回放行是必需的（多进程、本地服务、TestClient 都用它），但它会顺带把
        **所有走本地代理的外网流量**放行掉：本机 `getproxies()` 实测返回
        `http://127.0.0.1:10808`，而 `quantbox/data/crypto.py:25` 的
        `_system_proxies()` 正是读它（Windows 下读 WinINET 注册表），
        `make_exchange` / `okx_perp` / `broker` / `okx_ws` 四处都会带上这个代理。
        于是 ccxt 连的是 `127.0.0.1:10808` —— 环回, 放行, 既没拦也没记录。

        本轮就是这么被骗过去的：加完拦截器后全量跑, OKX 一次都没出现在出站清单里,
        而在此之前那个测试真的因为 `www.okx.com` 读超时红过。

        把代理探测中和掉, ccxt 就会直连真实 IP, 拦截器才看得见真实目的地。
        标了 `network` 的测试要恢复真代理 —— 部分数据源本来就得靠它才能通。
        """
        return real_getproxies() if _NET_ALLOWED else {}

    def _guard(self, address):
        if _is_loopback(address):
            return real_connect(self, address)
        node = _NET_CURRENT or "<collection>"
        _NET_ATTEMPTS.setdefault(node, set()).add(_describe(address))
        _NET_PATHS.setdefault(node, set()).add(" <- ".join(reversed(_project_frames())))
        if _NET_ALLOWED:
            return real_connect(self, address)
        raise BlockedNetworkError(
            f"测试期禁止出站连接: {_describe(address)}\n"
            f"  测试: {node}\n"
            "  调用路径(仓库内, 由内向外):\n    "
            + "\n    ".join(reversed(_project_frames())) + "\n"
            "  要么给该测试加 @pytest.mark.network(它就该在断网时 skip 而非失败),\n"
            "  要么注入假数据源/交易所(优先, 测试本就不该依赖外网)。"
        )

    def _guard_ex(self, address):
        if _is_loopback(address) or _NET_ALLOWED:
            return real_connect_ex(self, address)
        node = _NET_CURRENT or "<collection>"
        _NET_ATTEMPTS.setdefault(node, set()).add(_describe(address))
        _NET_PATHS.setdefault(node, set()).add(" <- ".join(reversed(_project_frames())))
        return 111  # ECONNREFUSED 语义, 与断网同形

    socket.socket.connect = _guard
    socket.socket.connect_ex = _guard_ex
    urllib.request.getproxies = _guarded_getproxies
    try:
        yield
    finally:
        socket.socket.connect = real_connect
        socket.socket.connect_ex = real_connect_ex
        urllib.request.getproxies = real_getproxies


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """把出站尝试写进终端汇总。

    刻意用这个钩子而不是在 session fixture 的 teardown 里 `print`：后者的输出既依赖
    `-s`，又落在 pytest 自己的汇总之后，实测**根本看不到**（本轮先写成 print，
    全量跑完在日志里搜不到任何一行报告，才发现选错了出口）。
    `pytest_terminal_summary` 是 pytest 为"会话末尾追加一段报告"提供的正规出口。

    这份清单包含**被降级吞掉**的尝试：因为拦截异常是 OSError 同形，生产代码的
    `except Exception` 会把它当断网处理并优雅降级，测试照常绿——那样就学不到
    "这个测试其实在依赖外网"。所以拦截与汇报两件事都要做。
    """
    if not _NET_ATTEMPTS:
        return
    terminalreporter.section("出站连接尝试（含已被降级吞掉的）")
    for node, addrs in sorted(_NET_ATTEMPTS.items()):
        marked = " [已标 network]" if node in _NET_MARKED else ""
        terminalreporter.write_line(f"{node}{marked}")
        shown = sorted(addrs)
        terminalreporter.write_line(
            f"    目标: {shown if len(shown) <= 4 else shown[:4] + ['...共 %d 个' % len(shown)]}"
        )
        for path in sorted(_NET_PATHS.get(node, ())):
            terminalreporter.write_line(f"    路径: {path}")
    terminalreporter.write_line(
        f"共 {len(_NET_ATTEMPTS)} 个测试尝试出站。未标 network 的应改为注入假数据源。"
    )


@pytest.fixture(autouse=True)
def _network_marker_gate(request):
    """按测试的 `network` 标记决定放行与否，并记录当前 nodeid 便于报错定位。"""
    global _NET_ALLOWED, _NET_CURRENT
    _NET_ALLOWED = request.node.get_closest_marker("network") is not None
    _NET_CURRENT = request.node.nodeid
    if _NET_ALLOWED:
        _NET_MARKED.add(_NET_CURRENT)
    yield
    _NET_ALLOWED = False
    _NET_CURRENT = ""


class _NetworkGate:
    """给测试观察拦截器状态的把手。

    **不要在测试里写 `from tests.conftest import ...`**：pytest 把本文件当作顶层模块
    `conftest` 导入，而 `import tests.conftest` 会再造一份**独立副本**（`tests/` 是
    PEP 420 命名空间包，没有 `__init__.py`）。两份模块的全局变量互不相通，于是
    测试读到的 `_NET_ALLOWED` 永远是 False、`except BlockedNetworkError` 也捕不到
    真正抛出的那个类——断言的是一个幻影。本轮就真的踩了这个坑（3 个测试同时红，
    错误信息里一边是 `conftest.BlockedNetworkError`、一边是
    `<module 'tests.conftest'>`）。用 fixture 取值就没有这个问题。
    """

    error_type = BlockedNetworkError

    @property
    def allowed(self) -> bool:
        return _NET_ALLOWED

    @property
    def attempts(self) -> dict[str, set[str]]:
        return _NET_ATTEMPTS


@pytest.fixture
def outbound_network_gate() -> _NetworkGate:
    return _NetworkGate()


# ------------------------------------------------- real-data-tree sentinel


def _stray_paths() -> list[str]:
    found: list[str] = []
    for tree in GUARDED_TREES:
        base = REPO_ROOT / tree
        if not base.is_dir():
            continue
        for p in base.rglob(STRAY_GLOB):
            found.append(str(p.relative_to(REPO_ROOT)))
    return sorted(found)


def _in_archive_scope(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    return any(norm.startswith(sub + "/") or norm == sub for sub in ARCHIVE_SCOPE_SUBTREES)


def _archive_scope_strays() -> list[str]:
    """只挑落在归档范围内的残留——这些会真的弄坏不可重建数据的备份校验。"""
    return [p for p in _stray_paths() if _in_archive_scope(p)]


@pytest.fixture(scope="session", autouse=True)
def _guard_real_data_trees():
    """会话前后对比真实数据树里的 `pytest-*` 残留，按严重度分级。

    * 归档范围内（data/pit、data/events、data/sync、data/crypto_perp、
      reports/automation、reports/experiments）出现残留 → 硬失败。哪怕是历史遗留：
      它现在就让 `data-archive create` 处于会校验失败的状态。
    * 归档范围外（如 data/_tmp）的历史遗留 → 只报告。它不影响备份，
      但仍是"测试写进了真实数据树"的痕迹，值得知道。
    * 本轮**新增**的残留（任何位置）→ 先清理再失败，不把脏数据留在真实树里。
    """
    before = set(_stray_paths())
    pre_critical = _archive_scope_strays()
    if pre_critical:
        raise AssertionError(
            "归档范围内存在 pytest 残留（v78 事故形态，会让不可重建数据归档校验失败）：\n  "
            + "\n  ".join(pre_critical)
            + "\n请先清理，再跑测试。"
        )
    if before:
        print(
            f"\n[conftest] 注意：真实数据树里有 {len(before)} 个 pytest-* 残留，"
            f"均在归档范围之外（不影响备份），本轮未造成："
            f"{sorted(before)[:3]}{' ...' if len(before) > 3 else ''}"
        )
    yield
    after = set(_stray_paths())
    created = sorted(after - before)
    if created:
        # 主动清掉自己造成的污染，再失败——不要把脏数据留在真实数据树里。
        for rel in created:
            target = REPO_ROOT / rel
            try:
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target, ignore_errors=True)
                else:
                    target.unlink(missing_ok=True)
            except OSError:
                pass
        raise AssertionError(
            "本轮测试在真实数据树里创建了 pytest 临时路径（v78 事故的复发形态）：\n  "
            + "\n  ".join(created)
            + "\n已尝试清理。请检查是否有测试把 basetemp / DATA_DIR 指向了真实 data/ 或 reports/。"
        )


@pytest.fixture(scope="session", autouse=True)
def _guard_v2_trial_ledger():
    """把 v2 全局试验账本的默认路径重定向到临时目录，并对真实制品做指纹比对。

    v2.13 事故形态（已发生一次，代价是 4 条 amendment）：
    `run_layer2_gate_suite(trial_ledger=None)` 会落到 `DEFAULT_LEDGER_PATH`，
    也就是**真实审计制品** `reports/v2_global_trial_ledger.json`。有两个测试一直
    这么调，只因 `record()` 的幂等守卫在写盘之前 return、而真实账本里唯一那条
    记录一直命中，才始终没出事。trial_id 口径一变，守卫失配，写盘路径生效，
    整份文档被代码常量重建，`amendments` 静默消失、schema 从 v5 被打回 v4。

    这个 fixture 做两件事，与 `_guard_real_data_trees`（v78 事故的守卫）同一思路：

    1. **重定向**：默认路径指向临时文件，于是「忘了传 trial_ledger」不再是事故，
       只是用了个空账本（会被断言抓到，因为 N 与预期不符）；
    2. **前后指纹比对**：万一还有我没堵住的写入路径，真实制品一变就硬失败，
       而不是等到几个月后有人读文件时才发现。

    真实账本的 N 直接决定所有候选的 DSR 门槛，它被测试污染一次，之后每一次
    统计判决都建立在错的 N 上--这类污染必须在会话内就爆出来。
    """
    import hashlib
    import tempfile

    from quantbox.research import v2_trial_ledger as _ledger_mod

    real = _ledger_mod.DEFAULT_LEDGER_PATH

    def _fingerprint() -> str | None:
        if not real.exists():
            return None
        return hashlib.sha256(real.read_bytes()).hexdigest()

    before = _fingerprint()
    tmp_dir = Path(tempfile.mkdtemp(prefix="v2ledger-guard-"))
    redirected = tmp_dir / "v2_global_trial_ledger.json"

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_ledger_mod, "DEFAULT_LEDGER_PATH", redirected)
        # dataclass 的字段默认值在类创建时就绑定成了类属性，只改模块全局挡不住
        # `GlobalTrialLedger()` 这种无参构造--两处都要改。
        mp.setattr(_ledger_mod.GlobalTrialLedger, "path", redirected)
        yield

    shutil.rmtree(tmp_dir, ignore_errors=True)
    after = _fingerprint()
    if before != after:
        raise AssertionError(
            "本轮测试改动了真实的 v2 全局试验账本 "
            f"({real})：\n  before sha256={before}\n  after  sha256={after}\n"
            "它是 append-only 审计制品，N 决定所有候选的 DSR 门槛。"
            "请检查是否有调用点绕过了 DEFAULT_LEDGER_PATH 重定向（例如把绝对路径"
            "硬写进测试，或自己拼 reports/ 路径）。"
        )


@pytest.fixture(scope="session", autouse=True)
def _guard_v2_validation_ledger():
    """验证通道的账本 / 锚 / 判决制品：默认路径重定向 + 真实制品前后指纹比对（2026-09-28）。

    每个候选的窗口只能读一次、每个窗口起点只能冻结一份名单。测试一旦落到真实
    账本，就会凭空多出一次 look，或把一个真实窗口起点永久占掉--这比写坏全局 N
    更难补救。思路与 `_guard_v2_trial_ledger` 相同。
    """
    import hashlib
    import tempfile

    from quantbox.research import v2_validation_channel as _vc
    from quantbox.research import v2_validation_runner as _vr

    real_files = (_vc.DEFAULT_LEDGER_PATH, _vc.DEFAULT_ANCHOR_PATH)
    real_artifacts = _vr.DEFAULT_ARTIFACT_DIR

    def _fingerprint() -> list:
        prints: list = [
            hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
            for p in real_files
        ]
        prints.append(
            sorted(str(p) for p in real_artifacts.rglob("*")) if real_artifacts.exists() else None
        )
        return prints

    before = _fingerprint()
    tmp_dir = Path(tempfile.mkdtemp(prefix="v2validation-guard-"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_vc, "DEFAULT_LEDGER_PATH", tmp_dir / "v2_validation_ledger.json")
        mp.setattr(_vc, "DEFAULT_ANCHOR_PATH", tmp_dir / "V2_VALIDATION_ANCHOR.json")
        # dataclass 字段默认值在类创建时已绑定，只改模块全局挡不住无参构造。
        mp.setattr(_vc.ValidationLedger, "path", tmp_dir / "v2_validation_ledger.json")
        mp.setattr(_vr, "DEFAULT_ARTIFACT_DIR", tmp_dir / "artifacts")
        yield

    shutil.rmtree(tmp_dir, ignore_errors=True)
    after = _fingerprint()
    if before != after:
        raise AssertionError(
            "本轮测试改动了真实的验证通道制品（账本 / 锚 / 判决目录）：\n"
            f"  before={before}\n  after ={after}\n"
            "每个候选的窗口只能读一次；请检查是否有调用点绕过了默认路径重定向。"
        )


@pytest.fixture(scope="session", autouse=True)
def _guard_v2_look_log():
    """look log（2026-09-28）：默认路径重定向 + 真实文件前后指纹比对。

    真实语料上的每一次历史回测都会先写 look log，而不少测试确实在真实本地语料上跑
    层②套件。落到真实文件的话，每跑一次测试就凭空多出几条"通道期筛选"，所有之后
    冻结的名单窗口都会被拉长。思路与 `_guard_v2_trial_ledger` 相同。
    """
    import hashlib
    import tempfile

    from quantbox.research import v2_look_log as _looks

    real = _looks.DEFAULT_LOOK_LOG_PATH

    def _fingerprint() -> str | None:
        return hashlib.sha256(real.read_bytes()).hexdigest() if real.exists() else None

    before = _fingerprint()
    tmp_dir = Path(tempfile.mkdtemp(prefix="v2looklog-guard-"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_looks, "DEFAULT_LOOK_LOG_PATH", tmp_dir / "session.jsonl")
        yield tmp_dir
    shutil.rmtree(tmp_dir, ignore_errors=True)
    after = _fingerprint()
    if before != after:
        raise AssertionError(
            f"本轮测试改动了真实的 look log ({real})：\n"
            f"  before sha256={before}\n  after  sha256={after}\n"
            "它决定通道期的筛选数 n_screened；请检查是否有调用点绕过了默认路径重定向。"
        )


@pytest.fixture(autouse=True)
def _isolate_v2_look_log(_guard_v2_look_log):
    """每个测试一份新的 look log：一个测试的 look 不能改变另一个测试的 n_screened。

    用独立的 MonkeyPatch 实例，测试自己调用 `monkeypatch.undo()` 时不会顺带撤掉它
    （撤掉了也只会回落到会话级的临时文件，碰不到真实文件）。
    """
    import uuid

    from quantbox.research import v2_look_log as _looks

    mp = pytest.MonkeyPatch()
    mp.setattr(_looks, "DEFAULT_LOOK_LOG_PATH", _guard_v2_look_log / f"{uuid.uuid4().hex}.jsonl")
    yield
    mp.undo()


@pytest.fixture(scope="session", autouse=True)
def _guard_v2_paper():
    """M1 纸面前向测试（2026-09-28）：账本 / 制品 / 纸面语料默认路径重定向 + 真实制品指纹比对。

    纸面账本里的每次读取都算数（read_open 先于任何前向计算写入）。测试落到真实账本会
    凭空多出读取，甚至抢先写下唯一一次判决；落到真实纸面语料会改写它的状态文件。
    思路与 `_guard_v2_validation_ledger` 相同。
    """
    import hashlib
    import tempfile

    from quantbox.research import v2_paper_data as _paper_data
    from quantbox.research import v2_paper_m1 as _paper

    real_ledger = _paper.DEFAULT_LEDGER_PATH
    real_artifacts = _paper.DEFAULT_ARTIFACT_DIR
    real_root = _paper_data.DEFAULT_PAPER_ROOT
    state_files = [
        real_root / name
        for name in (_paper_data.CORPUS_FILE, _paper_data.OKX_STATE_FILE, _paper_data.BINANCE_STATE_FILE)
    ]

    def _fingerprint() -> list:
        prints: list = [
            hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
            for p in (real_ledger, *state_files)
        ]
        prints.append(
            sorted(str(p) for p in real_artifacts.rglob("*")) if real_artifacts.exists() else None
        )
        return prints

    before = _fingerprint()
    tmp_dir = Path(tempfile.mkdtemp(prefix="v2paper-guard-"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_paper, "DEFAULT_LEDGER_PATH", tmp_dir / "v2_paper_ledger.jsonl")
        mp.setattr(_paper, "DEFAULT_ARTIFACT_DIR", tmp_dir / "artifacts")
        mp.setattr(_paper_data, "DEFAULT_PAPER_ROOT", tmp_dir / "crypto_paper")
        yield tmp_dir
    shutil.rmtree(tmp_dir, ignore_errors=True)
    after = _fingerprint()
    if before != after:
        raise AssertionError(
            "本轮测试改动了真实的纸面测试制品（账本 / 语料状态 / 读取制品）：\n"
            f"  before={before}\n  after ={after}\n"
            "每次纸面读取都算数；请检查是否有调用点绕过了默认路径重定向。"
        )


# ------------------------------------------------------- factory fixtures


@pytest.fixture
def synth_ohlcv():
    """合成日线工厂。

    默认给出一条温和上行、成交额远超 min_amount(1e8) 的序列，
    足以通过 `_score_date` 的价格 / 成交额 / 追高三道门。
    """

    def _make(
        bars: int = 300,
        start: str = "2024-01-01",
        start_price: float = 12.0,
        drift: float = 0.0008,
        vol: float = 0.012,
        seed: int = 0,
        with_amount: bool = True,
    ) -> pd.DataFrame:
        idx = pd.bdate_range(start, periods=bars)
        rng = np.random.default_rng(seed)
        close = start_price * np.exp(np.cumsum(rng.normal(drift, vol, bars)))
        data = {
            "open": close * 0.995,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": 3_000_000.0,
        }
        if with_amount:
            data["amount"] = close * 3_000_000.0 * 100
        return pd.DataFrame(data, index=idx)

    return _make


@pytest.fixture
def ashare_universe(tmp_path, synth_ohlcv):
    """在隔离目录里写 N 只票的日线，返回 (root, symbols)。

    root 可直接喂给 `DataStore(root=...)`。绝不写真实 data/。
    """

    def _make(n: int = 8, bars: int = 300, root: Path | None = None) -> tuple[Path, list[str]]:
        base = Path(root) if root is not None else tmp_path
        folder = base / "ashare"
        folder.mkdir(parents=True, exist_ok=True)
        syms: list[str] = []
        for k in range(n):
            sym = f"{600000 + k:06d}"
            synth_ohlcv(bars=bars, seed=k).to_parquet(folder / f"{sym}_1d.parquet")
            syms.append(sym)
        return base, syms

    return _make


@pytest.fixture
def synth_index():
    """合成沪深300 日线，供打桩 `ashare.fetch_index_daily`。"""

    def _make(bars: int = 600, start: str = "2023-06-01", lo: float = 3300.0,
              hi: float = 3900.0) -> pd.DataFrame:
        idx = pd.bdate_range(start, periods=bars)
        close = np.linspace(lo, hi, bars)
        return pd.DataFrame(
            {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
            index=idx,
        )

    return _make
