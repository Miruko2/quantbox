# -*- coding: utf-8 -*-
"""历史沙盒边界闸的守卫。

背景（`CRYPTO_BRIEF_HANDOFF.md` §3.14 ③ 与 2026-08-28 的前瞻区读取审计）：
`swing_backtest` / `swing_probe` / `funding_carry_probe` 三条 v1 研究线把回测窗口
锚在**语料末端**（`data_end = mark.index.max()`），而 `HISTORY_END` 之后是前瞻
专用区。2026-08-22 的语料刷新把 OKX 1h 推到 `2026-08-22 09:00`，于是这三条线
下次一跑就会把前瞻区读进 PnL。制品审计证明它们自 2026-07-11 起没跑过，所以当时
还是隐患而不是污染——本文件钉住"隐患已被封住"。

这些测试在 `history_sandbox` 落地之前**会红**（装载器那三条会返回越界行），
这是刻意的：只有先红过才能证明它们钉住了真东西。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.research.candidate_spec_v2 import HISTORY_END
from quantbox.research.history_sandbox import (
    SANDBOX_ATTR,
    HistorySandboxWarning,
    clamp_to_history_sandbox,
    history_sandbox_cutoff,
)

CUTOFF = pd.Timestamp(HISTORY_END)


def _hourly(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="1h")


# ---------------------------------------------------------------- 边界唯一来源

def test_boundary_has_exactly_one_source_of_truth():
    """边界不得在本模块里被复制。

    仓库已有"同一个 funding 空洞边界三份拷贝"的教训（§3.11 ②）。推进边界是需要
    留痕的裁定，必须只改 `candidate_spec_v2.HISTORY_END` 一处。
    """
    from quantbox.research import history_sandbox

    assert history_sandbox.HISTORY_END is HISTORY_END
    assert history_sandbox_cutoff() == pd.Timestamp(HISTORY_END)


def test_cutoff_matches_the_v2_execution_shell_word_for_word():
    """与 v2 执行壳的截断口径必须逐字相同。

    执行壳用的是 `cutoff = pd.Timestamp(as_of)` 再 `index <= cutoff`。两处口径不同
    会让同一份语料在两条研究线上差一根 bar，而那种差别没人看得出来。
    """
    idx = _hourly("2026-07-11 20:00", "2026-07-12 04:00")
    frame = pd.DataFrame({"close": np.arange(len(idx), dtype=float)}, index=idx)

    with pytest.warns(HistorySandboxWarning):
        clamped = clamp_to_history_sandbox(frame, name="probe")

    # 边界当天的 00:00 那根**包含在内**（`<=`），01:00 起被丢弃。
    assert clamped.index.max() == pd.Timestamp("2026-07-12 00:00")
    assert pd.Timestamp("2026-07-12 00:00") in clamped.index
    assert pd.Timestamp("2026-07-12 01:00") not in clamped.index


# ------------------------------------------------------------------ 截断语义

def test_clamp_drops_beyond_and_leaves_inside_rows_bit_identical():
    idx = _hourly("2026-07-01", "2026-08-22 09:00")
    frame = pd.DataFrame({"close": np.arange(len(idx), dtype=float)}, index=idx)

    with pytest.warns(HistorySandboxWarning):
        clamped = clamp_to_history_sandbox(frame, name="BTC/USDT ohlcv_1h")

    assert clamped.index.max() <= CUTOFF
    assert len(clamped) < len(frame)
    # 边界内的行必须逐位不变——截断只准砍尾，不准重算任何东西。
    inside = frame[frame.index <= CUTOFF]
    pd.testing.assert_frame_equal(clamped, inside, check_exact=True)


def test_clamp_is_a_zero_cost_noop_when_nothing_is_beyond():
    """没有越界行时返回原对象且**不警告**。

    每次加载都响一声只会训练人忽略它（与 §9.3「每周期闪一次黄」同一判据）。
    """
    idx = _hourly("2024-01-01", "2024-03-01")
    frame = pd.DataFrame({"close": np.arange(len(idx), dtype=float)}, index=idx)

    with warnings_as_errors():
        clamped = clamp_to_history_sandbox(frame, name="inside-sandbox")

    assert clamped is frame
    assert SANDBOX_ATTR not in clamped.attrs


def test_clamp_discloses_what_it_dropped():
    idx = _hourly("2026-07-10", "2026-08-22 09:00")
    frame = pd.DataFrame({"close": np.arange(len(idx), dtype=float)}, index=idx)

    with pytest.warns(HistorySandboxWarning, match="forward-only zone"):
        clamped = clamp_to_history_sandbox(frame, name="BTC/USDT funding")

    disclosure = clamped.attrs[SANDBOX_ATTR]
    assert disclosure["boundary"] == str(CUTOFF)
    assert disclosure["corpus_end"] == str(pd.Timestamp("2026-08-22 09:00"))
    assert disclosure["clamped_end"] == str(CUTOFF)
    assert disclosure["rows_dropped"] == int((frame.index > CUTOFF).sum())
    assert disclosure["rows_dropped"] > 0


def test_clamp_fails_closed_on_tz_aware_index():
    """带时区索引不猜、不静默转换——直接拒绝。

    tz-aware 与 naive cutoff 比较会抛或给出错误结果，而"错误结果"在这里意味着
    静默漏放前瞻数据。三个装载器都是先归一再截断。
    """
    idx = pd.date_range("2026-08-01", periods=5, freq="1h", tz="UTC")
    frame = pd.DataFrame({"close": [1.0] * 5}, index=idx)

    with pytest.raises(ValueError, match="naive UTC"):
        clamp_to_history_sandbox(frame, name="tz-aware")


def test_clamp_fails_closed_without_a_datetime_index():
    frame = pd.DataFrame({"close": [1.0, 2.0]}, index=[0, 1])
    with pytest.raises(TypeError, match="DatetimeIndex"):
        clamp_to_history_sandbox(frame, name="not-datetime")


# ------------------------------------------------- 三条研究线的装载器（真正的洞）

def _write_swing_corpus(root, *, end: str):
    folder = root / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    folder.mkdir(parents=True, exist_ok=True)
    idx = _hourly("2022-03-01", end)
    n = len(idx)
    close = 40000.0 + np.arange(n, dtype=float)
    pd.DataFrame(
        {
            "open": close, "high": close + 5.0, "low": close - 5.0,
            "close": close, "volume": np.full(n, 10.0),
        },
        index=idx,
    ).to_parquet(folder / "ohlcv_1h.parquet")

    f_idx = pd.date_range("2022-03-01", end, freq="8h")
    pd.DataFrame({"rate": np.full(len(f_idx), 0.0001)}, index=f_idx).to_parquet(
        folder / "funding.parquet"
    )

    mark = pd.DataFrame({"close": close}, index=idx)
    mark.to_parquet(folder / "mark_1h.parquet")
    pd.DataFrame(
        {"contract_basis_bps": np.full(n, 3.0)}, index=idx
    ).to_parquet(folder / "basis_1h.parquet")

    (folder / "funding_known_gaps.json").write_text(
        json.dumps({"gaps": []}), encoding="utf-8"
    )
    return folder


def test_load_swing_data_never_returns_bars_past_the_boundary(tmp_path):
    """这条在闸落地之前是红的：语料到 2026-08-22，旧实现原样返回。"""
    from quantbox.research.swing_backtest import load_swing_data

    _write_swing_corpus(tmp_path, end="2026-08-22 09:00")

    with pytest.warns(HistorySandboxWarning):
        ohlcv, funding, _gaps = load_swing_data(root=tmp_path)

    assert ohlcv.index.max() <= CUTOFF, "ohlcv 漏出了前瞻专用区"
    assert funding.index.max() <= CUTOFF, "funding 漏出了前瞻专用区"


def test_load_mark_funding_never_returns_rows_past_the_boundary(tmp_path):
    """funding_carry_probe 的 9 个探针全部经过这个咽喉。"""
    from quantbox.research.funding_carry_probe import load_perp_mark_and_funding

    _write_swing_corpus(tmp_path, end="2026-08-22 09:00")

    with pytest.warns(HistorySandboxWarning):
        mark, funding, _gaps = load_perp_mark_and_funding(root=tmp_path)

    assert mark.index.max() <= CUTOFF, "mark 漏出了前瞻专用区"
    assert funding.index.max() <= CUTOFF, "funding 漏出了前瞻专用区"


def test_load_perp_basis_never_returns_rows_past_the_boundary(tmp_path):
    from quantbox.research.funding_carry_probe import load_perp_basis

    _write_swing_corpus(tmp_path, end="2026-08-22 09:00")

    with pytest.warns(HistorySandboxWarning):
        basis = load_perp_basis(root=tmp_path)

    assert basis.index.max() <= CUTOFF, "basis 漏出了前瞻专用区"


def test_loaders_do_not_warn_when_the_corpus_ends_inside_the_sandbox(tmp_path):
    """语料还没长到边界时，三个装载器都必须安静。"""
    from quantbox.research.funding_carry_probe import (
        load_perp_basis,
        load_perp_mark_and_funding,
    )
    from quantbox.research.swing_backtest import load_swing_data

    _write_swing_corpus(tmp_path, end="2026-06-01")

    with warnings_as_errors():
        ohlcv, funding, _ = load_swing_data(root=tmp_path)
        mark, f2, _ = load_perp_mark_and_funding(root=tmp_path)
        basis = load_perp_basis(root=tmp_path)

    for frame in (ohlcv, funding, mark, f2, basis):
        assert frame.index.max() <= CUTOFF


# ------------------------------------------------------------ 纵深防御：切窗函数

def test_split_train_oos_anchor_never_lands_past_the_boundary():
    """`ohlcv` 是参数，调用方可能递进来一份没截过的原始语料。

    `data_end` 直接锚在它末端，所以切窗函数自己也要截一次。
    """
    from quantbox.research.swing_backtest import split_train_oos

    idx = _hourly("2022-03-01", "2026-08-22 09:00")
    n = len(idx)
    close = 40000.0 + np.arange(n, dtype=float)
    raw = pd.DataFrame(
        {
            "open": close, "high": close + 5.0, "low": close - 5.0,
            "close": close, "volume": np.full(n, 10.0),
        },
        index=idx,
    )

    with pytest.warns(HistorySandboxWarning):
        _fit, oos, _train_start, train_end = split_train_oos(raw, months=24)

    assert train_end <= CUTOFF
    assert oos.index.max() <= CUTOFF


def test_multiwindow_split_anchor_never_lands_past_the_boundary():
    from quantbox.research.swing_backtest import multiwindow_split

    idx = _hourly("2021-03-01", "2026-08-22 09:00")
    n = len(idx)
    close = 40000.0 + np.arange(n, dtype=float)
    raw = pd.DataFrame(
        {
            "open": close, "high": close + 5.0, "low": close - 5.0,
            "close": close, "volume": np.full(n, 10.0),
        },
        index=idx,
    )

    with pytest.warns(HistorySandboxWarning):
        windows = multiwindow_split(raw, n_windows=3)

    assert windows, "应切出窗口"
    for _i, _fit, _oos, _val_start, val_end in windows:
        assert val_end <= CUTOFF


# --------------------------------------------------------------------- 工具

class warnings_as_errors:
    """把 HistorySandboxWarning 升级成异常的上下文管理器。

    比 `pytest.warns(None)` 可靠：后者在 pytest 8 已被移除，而"断言没有警告"
    正是本文件两条测试的要点。
    """

    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("error", HistorySandboxWarning)
        return self

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


# ------------------------------------------- universe_snapshot（同一 bug 的第三例）

def _write_universe_corpus(root, *, symbol: str = "BTC/USDT", end: str):
    """给 `compute_universe_snapshot` 造一份能真正过资格的全维度语料。

    门槛都要真的过，否则测的是 ineligible 分支而不是范围：30 天滚动日均成交额
    >= 1M USDT、完整度 >= 95%、mark/index/basis 对齐、funding 回看 7 天无空洞、
    上市 >= 180 天。
    """
    inst = symbol.replace("/", "-") + "-SWAP"
    folder = root / "crypto_perp" / "okx" / inst
    folder.mkdir(parents=True, exist_ok=True)

    idx = _hourly("2021-01-01", end)
    n = len(idx)
    close = 40000.0 + np.arange(n, dtype=float) * 0.01
    pd.DataFrame(
        {
            "open": close, "high": close + 5.0, "low": close - 5.0,
            "close": close, "volume": np.full(n, 10.0),
        },
        index=idx,
    ).to_parquet(folder / "ohlcv_1h.parquet")

    pd.DataFrame({"close": close}, index=idx).to_parquet(folder / "mark_1h.parquet")
    pd.DataFrame({"close": close}, index=idx).to_parquet(folder / "index_1h.parquet")
    pd.DataFrame(
        {"contract_basis_bps": np.full(n, 3.0)}, index=idx
    ).to_parquet(folder / "basis_1h.parquet")

    f_idx = pd.date_range("2021-01-01", end, freq="8h")
    pd.DataFrame({"rate": np.full(len(f_idx), 0.0001)}, index=f_idx).to_parquet(
        folder / "funding.parquet"
    )

    # listTime 2021-01-01（>=180 天历史），state=live，base 不在排除清单
    list_ms = int(pd.Timestamp("2021-01-01").timestamp() * 1000)
    (folder / "specs.jsonl").write_text(
        json.dumps({
            "okx": {"listTime": list_ms, "state": "live"},
            "unified": {"base": symbol.split("/")[0]},
        }) + "\n",
        encoding="utf-8",
    )
    (folder / "costs.json").write_text(json.dumps({"base": {}}), encoding="utf-8")
    (folder / "funding_known_gaps.json").write_text(
        json.dumps({"gaps": []}), encoding="utf-8"
    )
    return folder


def test_universe_snapshot_default_scope_stops_at_the_boundary(tmp_path):
    """默认调仓日铺到语料末端——与 `data_end = mark.index.max()` 同一个形状。

    2026-07-12 那份真实快照恰好止于边界是**时间巧合**（当天语料正好到那里）。
    语料刷新到 2026-08-22 之后，同一条命令会往前瞻专用区铺 41 天。这条在闸落地
    之前是红的。
    """
    from quantbox.research.universe_snapshot import compute_universe_snapshot

    _write_universe_corpus(tmp_path, end="2026-08-22 09:00")

    with pytest.warns(HistorySandboxWarning):
        snap = compute_universe_snapshot(["BTC/USDT"], root=tmp_path)

    dates = sorted(snap["per_date"])
    assert dates, "应生成调仓日"
    assert max(dates)[:10] <= HISTORY_END, f"调仓日铺进了前瞻专用区: {max(dates)}"


def test_universe_snapshot_verdicts_inside_the_sandbox_are_unchanged(tmp_path):
    """截断**不改变**沙盒内任何一天的资格判定 —— 所以 `RULE_VERSION` 不用提升。

    模块自己的规则是"任何资格口径变更都必须提升 RULE_VERSION 并让旧 snapshot
    失效"。本次改的是**范围**（不再生成越界的调仓日），不是口径，而"不是口径"
    这句话必须被证明而不是声称：同一个沙盒内日期，在(a)长过边界的语料与(b)物理
    截到边界的语料上，逐日 payload 必须逐位相同。

    为什么它本该相同：每天的窗口是 `[rb_date-30d, rb_date]`，锚在 rb_date 而不是
    语料末端，所以沙盒内的窗口从来不含越界行；而砍尾也不会造出新的 funding 空洞。
    这条测试把这个论证钉住，防止将来有人把某个统计量改成全样本口径。
    """
    from quantbox.research.universe_snapshot import compute_universe_snapshot

    long_root = tmp_path / "long"
    short_root = tmp_path / "short"
    long_root.mkdir()
    short_root.mkdir()
    _write_universe_corpus(long_root, end="2026-08-22 09:00")
    _write_universe_corpus(short_root, end=HISTORY_END + " 00:00")

    probe_dates = [
        pd.Timestamp("2026-06-30"),
        pd.Timestamp("2026-07-11"),
        pd.Timestamp(HISTORY_END),
    ]

    with pytest.warns(HistorySandboxWarning):
        from_long = compute_universe_snapshot(
            ["BTC/USDT"], rebalance_dates=list(probe_dates), root=long_root
        )
    with warnings_as_errors():
        from_short = compute_universe_snapshot(
            ["BTC/USDT"], rebalance_dates=list(probe_dates), root=short_root
        )

    assert from_long["per_date"] == from_short["per_date"], (
        "沙盒内的资格判定被截断改变了 —— 那就不只是范围变化，RULE_VERSION 必须提升"
    )
    # 并且这些日子真的过了资格，否则上面比的是两份都空的 ineligible
    assert any(d["n_eligible"] == 1 for d in from_long["per_date"].values()), (
        "探针日期全部 ineligible，等价性比较因此没有意义；请修语料而不是删断言"
    )


# ============================================================================
# 让这个洞不可再犯：永续语料 x 窗口放置 的冻结登记表
# ============================================================================
#
# 为什么不用"扫语料末端锚点"那种守卫：实测全仓有 **75 个** `.index.max()` /
# `.index[-1]` / `max(ends)` 站点、横跨 29 个模块，其中绝大多数是 `quantbox/data/*`
# 的增量采集游标（合法且必要）。按那个口径守卫等于制造几十个假阳性，然后被人加
# noqa 绕过。
#
# 真正的危险签名要窄得多：**从 OKX 永续研究语料的末端推出研究窗口边界**。永续
# 语料就是 `HISTORY_END` 所管辖的那一份（`CRYPTO_DATA_AUDIT_BATCH0` §5.3）。
# `DataStore` 的 `data/<market>/` 缓存是另一条血脉、没有声明过边界，按构造不在范围内
# （见下面 harness 那条豁免）。
#
# 于是判据 = "既读永续语料、又放置窗口/日期范围"的模块必须被**逐个定性**：要么
# 经过 `clamp_to_history_sandbox`，要么带一条写明理由的豁免。新增一个这样的模块
# 会让本测试变红，逼一个人来看——这正是本轮需要它的原因：这个 bug 家族的三个实例
# 里，第三个（universe_snapshot）是人工排查漏掉的。
#
# 本守卫**不声称**证明了数据流安全。它声称的是：没有人能悄悄新增一个永续语料上的
# 窗口放置者。

REPO_ROOT = Path(__file__).resolve().parents[1]

# 判定"读永续语料"的信号（字符串级，与仓库其它冻结集守卫同一取舍：宁可多问一句）
_PERP_SIGNALS = (
    "crypto_perp", "dataset_dir",
    "ohlcv_1h.parquet", "mark_1h.parquet", "index_1h.parquet",
    "basis_1h.parquet", "funding.parquet", "specs.jsonl", "costs.json",
    "funding_known_gaps.json",
)
# 判定"放置研究窗口/日期范围"的信号
_WINDOW_SINKS = ("compute_splits", "multiwindow_windows", "date_range")

# 经 `clamp_to_history_sandbox` 收口的模块。
_CLAMPED = {
    "quantbox/research/swing_backtest.py",
    "quantbox/research/funding_carry_probe.py",
    "quantbox/research/universe_snapshot.py",
}

# 豁免必须写理由，而且理由要说清"为什么它不需要这条闸"，不是"它看起来没问题"。
_EXEMPT = {
    "quantbox/research/binance_metrics_v3_join.py": (
        "自带 fail-closed 边界：`end_ts > HISTORY_END` 即 raise，并把 history_end_guard 写进"
        " provenance。唯一例外（2026-09-28，paper_m1_v1）是 PaperForwardGrant：只由 v2_paper_m1 在"
        "纸面账本先记 read_open 之后铸造，本模块自己校验协议名、两个哈希与 as_of 上限；"
        "`write_pit_join` 不接许可证，研究路径上的 PIT 制品仍止于 HISTORY_END。比截断更严。"
    ),
    "quantbox/research/v2_paper_data.py": (
        "M1 纸面前向测试的语料层（2026-09-28 用户要求模拟交易 M1，协议 paper_m1_v1）：只写独立的"
        " data/crypto_paper，研究语料只读（播种复制 + v1 面板锚定）；`date_range` 只为 Binance"
        " metrics 前向面板排小时决策网格，不从语料末端推任何研究窗口。价格×metrics 连接越过"
        " HISTORY_END 只发生在 v2_paper_m1 记下 read_open 之后、凭 PaperForwardGrant。"
        "截到 HISTORY_END 等于纸面测试永远无数据可读。"
    ),
    "quantbox/research/window_corpus_audit.py": (
        "**刻意**不截：它的职责就是审计语料新鲜度与段边界，必须看到语料真实末端。"
        "截了它反而会让 corpus_freshness 永远报 0 落后（那条自检有守卫测试钉着）。"
    ),
    "quantbox/research/long_horizon_reversal.py": (
        "窗口来自冻结协议 `protocol['frozen_time_splits']`，不是语料末端；"
        "`date_range` 只把已给定的 start/end 切成 7 段。这是正确形状，无需闸。"
    ),
    "quantbox/research/v2_validation_runner.py": (
        "验证通道 v1 唯一获授权的前瞻读者（2026-09-28 用户裁定）：只对已冻结名单里、窗口已关闭、"
        "且验证账本已先记下 window_read 的候选，经 `ForwardReadAuthorization` 读到该窗口的 "
        "window_end 为止（壳自己校验上限）。`date_range` 只按冻结的窗口起止数应有的小时 bar"
        "（只读时间戳），不从语料末端推任何窗口。截到 HISTORY_END 等于让验证通道永远无数据可读。"
    ),
    "quantbox/research/pipeline_calibration.py": (
        "全流程空白对照（2026-09-28，零 N）：只**写**不读真实语料——每个合成世界写进临时目录"
        "（带 SYNTHETIC_CALIBRATION_CORPUS 哨兵），执行壳临时指向它、结束即恢复；`date_range` "
        "只生成合成世界自己的小时索引。验证内核在根目录落在真实 data 树内或缺哨兵时拒绝运行。"
    ),
    "quantbox/research/harness.py": (
        "`_evaluate_crypto_strategy` 锚的是 `DataStore.load(Market.CRYPTO, ...)`，"
        "即 `data/<market>/<symbol>_<tf>.parquet`——与 HISTORY_END 管辖的永续语料"
        "是两条血脉，那份缓存**没有声明过历史/前瞻边界**（属未决裁定）。而且 "
        "`compute_splits`/`multiwindow_windows` 本身与 A 股线共用，在这里加 crypto "
        "边界会把它强加到 A 股研究上。"
    ),
}


def _scan_perp_window_placers() -> dict[str, list[str]]:
    """返回 {模块相对路径: 命中的窗口 sink 列表}。"""
    found: dict[str, list[str]] = {}
    for path in sorted((REPO_ROOT / "quantbox").rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        if not any(signal in src for signal in _PERP_SIGNALS):
            continue
        sinks = [sink for sink in _WINDOW_SINKS if sink in src]
        if not sinks:
            continue
        found[path.relative_to(REPO_ROOT).as_posix()] = sinks
    return found


def test_every_perp_corpus_window_placer_is_classified():
    """新增"读永续语料 + 放置窗口"的模块必须显式定性，不能悄悄溜进来。"""
    found = _scan_perp_window_placers()
    classified = _CLAMPED | set(_EXEMPT)

    unclassified = sorted(set(found) - classified)
    assert not unclassified, (
        "以下模块既读 OKX 永续语料、又放置研究窗口/日期范围，但没有被定性：\n  "
        + "\n  ".join(f"{m} (sinks: {', '.join(found[m])})" for m in unclassified)
        + "\n\n二选一：\n"
        "  (a) 让它的语料经过 quantbox.research.history_sandbox."
        "clamp_to_history_sandbox，然后加进本文件的 _CLAMPED；\n"
        "  (b) 若它确实不需要这条闸，加进 _EXEMPT 并写明**为什么**"
        "（形如「窗口来自冻结协议」、「自带更严的 fail-closed」）。\n"
        "不要为了让本测试变绿而删掉这里的条目——这个 bug 家族已经有三个实例，"
        "第三个就是人工排查漏掉的。"
    )

    stale = sorted(classified - set(found))
    assert not stale, (
        "以下条目已登记但扫不到了（模块被删、改名，或不再读永续语料/不再放置窗口）：\n  "
        + "\n  ".join(stale)
        + "\n请同步删除登记，别让登记表变成考古层。"
    )


def test_clamped_perp_window_placers_actually_import_the_clamp():
    """登记为 clamped 的模块必须真的引用了闸——防止登记与代码脱钩。"""
    for module in sorted(_CLAMPED):
        src = (REPO_ROOT / module).read_text(encoding="utf-8")
        assert "clamp_to_history_sandbox" in src, (
            f"{module} 登记为 clamped，但源码里没有 clamp_to_history_sandbox。"
            "登记表不能替代代码。"
        )


def test_every_exemption_carries_a_substantive_reason():
    """豁免必须有实质理由。空字符串或"看起来没问题"级别的理由不算。"""
    for module, reason in sorted(_EXEMPT.items()):
        assert (REPO_ROOT / module).is_file(), f"豁免条目指向不存在的模块: {module}"
        assert len(reason.strip()) >= 40, (
            f"{module} 的豁免理由过短（{len(reason.strip())} 字）。"
            "豁免要说清为什么它不需要这条闸，而不是宣布它安全。"
        )


def test_the_three_known_instances_stay_clamped():
    """这个 bug 家族的三个已知实例，逐个钉住。

    分开写而不是只靠上面的登记表：登记表可以被改，而这三条是有 commit 与实测
    读数支撑的事实（XLM 993 根、universe 41 天）。谁要取消其中一条，得先解释
    那两个读数。
    """
    from quantbox.research import funding_carry_probe, swing_backtest, universe_snapshot

    for module in (swing_backtest, funding_carry_probe, universe_snapshot):
        assert hasattr(module, "clamp_to_history_sandbox"), (
            f"{module.__name__} 不再引用沙盒闸"
        )
