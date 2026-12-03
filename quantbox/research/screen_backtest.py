"""选股器历史回测: 验证"按打分选股"到底有没有超额收益。

借鉴qlib的三件套方法论(不引入其框架):
1. Rank IC / ICIR: 每期打分与未来N日收益的秩相关, 衡量因子预测力
2. 分层回测: 按分数分5档看未来收益是否单调递增(单调=打分有区分度)
3. TopK轮动组合: 每期持有分数最高的N只, 扣真实成本, 对比沪深300

三个配置同场对比(消融实验):
- combined: 技术分 + 事件分x6 (与线上选股器一致)
- tech:     纯技术分
- event:    纯事件分(>=2分, 站上60日线做趋势否决)

A股执行细节: 信号日收盘打分 -> 次日开盘成交(T+1无未来函数),
涨停开盘买不进/跌停开盘卖不出, 整手(100股), 佣金+印花税+滑点。

已知局限(诚实声明):
- 股票池=本地缓存(约1100只: 成交额前300 + 事件股), 存在幸存者偏差
- 历史ST状态/流通市值不可得, 风险过滤退化为 价格/成交额/60日涨幅 三条
- 人气榜/资金流/新闻加速度无历史数据, 事件分只含可回溯的7类事件
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from quantbox.core.fees import ASHARE_FEES
from quantbox.data import ashare
from quantbox.data.events import effective_weights
from quantbox.data.store import DataStore
from quantbox.data.sync_manifest import sidecar_path
from quantbox.config import get_config
from quantbox.data.signal_defs import (
    SMART_MA60_TOL, SMART_MIN_EVENT,
)
from quantbox.research.smart_money import (
    KEY_CATEGORY, SmartCandidate, allocate_smart_positions, select_smart_symbols,
)
from quantbox.paths import REPORTS_DIR
from quantbox.screener.ashare_screener import (
    AShareScreener,
    MIN_TECHNICAL_HISTORY_BARS,
)

CONFIGS = ("combined", "tech", "event", "smart", "smart_regime")
CONFIG_LABELS = {
    "combined": "综合(技术+事件x6)",
    "tech": "纯技术",
    "event": "纯事件(MA60否决)",
    "smart": "事件排序+技术否决",
    "smart_regime": "聪明钱+regime闸门(risk_off空仓)",
}
EVENT_WEIGHT = get_config().screen.event_weight
LOOKBACK_EVENT_DAYS = get_config().event_window.lookback_event_days
LOOKFWD_RELEASE_DAYS = get_config().event_window.lookfwd_release_days
DEFAULT_PIT_MAX_AGE_DAYS = 10

# Frozen cross-sectional data-quality policy.  The production list is Top10;
# research needs at least three candidate widths before ranking or factor
# analytics are meaningful.  This is not an alpha parameter and must not be
# lowered in response to observed performance.
SCORED_CROSS_SECTION_REFERENCE_TOP_N = 10
SCORED_CROSS_SECTION_MIN_WIDTH_MULTIPLE = 3
MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION = (
    SCORED_CROSS_SECTION_REFERENCE_TOP_N
    * SCORED_CROSS_SECTION_MIN_WIDTH_MULTIPLE
)
STRICT_REPLAY_SCORED_SYMBOL_POLICY_ID = (
    "strict_pit_minimum_scored_cross_section_v1"
)
STRICT_REPLAY_SCORED_SYMBOL_BLOCKER = (
    "fewer_than_30_scored_symbols_on_signal_date"
)
STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER = "portfolio_leg_silently_dropped"
# Primary strict-research config (protocol ashare_strict_pit_decision_v1).
STRICT_REPLAY_PRIMARY_CONFIG = "smart_regime"
# When as_of is set, pull enough index history that a frozen past window still
# remains inside the fetched series after tail truncation.
# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。
from quantbox.core.hashing import sha256_file as _shared_sha256_file

AS_OF_INDEX_BARS = 5000
# 非 as_of 路径的指数 bar 下限。此处历史上硬编码 600(≈2.4 年), 使 `--months 48`
# 被静默截成 30 个月——请求窗口与实际窗口不一致却不报错。fetch_index_daily 的
# `bars` 只是客户端尾部截取(源始终返回全史; 实测 bars=5000 可回溯到 2005-12-22),
# 因此按请求窗口放大不产生任何额外网络成本。保留 600 作为下限, 使既有默认窗口
# (months<=~28)的逐 bar 结果完全不变。
DEFAULT_INDEX_BARS = 600
TRADING_DAYS_PER_YEAR = 243
INDEX_BARS_MARGIN = 60
# start 由 months*30.5 近似推算, 指数首根 bar 允许比 start 晚这么多自然日;
# 超出即视为"指数历史不足以覆盖请求窗口"并 fail-closed, 而不是悄悄缩短窗口。
INDEX_COVERAGE_TOLERANCE_DAYS = 10


@dataclass
class ScreenBacktest:
    months: int = 12
    rebalance_days: int = 5  # 每N个交易日调仓
    top_n: int = 10
    cash: float = 1_000_000.0
    with_events: bool = True
    min_price: float = 3.0
    min_amount: float = 1e8
    max_pct_60d: float = 0.60
    store: DataStore = field(default_factory=lambda: DataStore())
    verbose: bool = True
    # qeval: 可选日期窗口(用于 train/validation/holdout 三段切分)。
    # 默认 None 时行为与历史完全一致(end=最新交易日, start=end-months)。
    start_date: pd.Timestamp | None = None
    end_date: pd.Timestamp | None = None
    # A0: 严格回放可重建性截断。设置后所有价格数据截断到 <= as_of，
    # 未来追加的 bar 不改变既有逻辑结果和证据 SHA。同时 end_date 默认取 as_of。
    as_of: pd.Timestamp | None = None
    # P0-A: PIT 快照感知——信号日 t 用"日期<=t 的最近一张快照"的 passed_risk_filter
    # 集合做股票池, 消除幸存者偏差(历史 ST/小市值/退市不可回溯)。无适用快照的信号日
    # 退回全池(现状), 并在 pit_coverage 标注覆盖率。默认 True: 有快照才生效, 当前
    # 快照稀少(仅末端几日)故对既有结论几乎无影响, 但覆盖率随每日快照累积增长。
    pit_aware: bool = True
    # PIT 快照最大陈旧天数。日常快照应每交易日生成；10自然日覆盖周末/长假，但不会让
    # 一张旧快照无限代表后续股票池。设0关闭陈旧保护(仅历史对拍)。
    pit_max_age_days: int = DEFAULT_PIT_MAX_AGE_DAYS
    # qeval 可传入完整权重快照，把权重内容钉进 config_hash/holdout 锁。
    # None 保持日常行为：读取 reports/event_weights.json 的最新校准值。
    event_weights: dict[str, float] | None = None
    # 陈旧/退市守卫: 信号日 t 距该股最后一根 bar 超过该天数(自然日)时, 视为已退市/
    # 长期停牌, 当日不可交易, 不纳入打分——否则会用陈旧收盘价"成交", 制造前视/幸存者
    # 偏差的反向污染(尤其回填退市股后)。15 天覆盖春节/国庆长假(最长~9-10日)且能识别
    # 退市(退市后与 t 的间隔无限增大)与长期停牌。设 0 关闭(复现旧口径用)。
    max_stale_days: int = 15
    # 并行打分进程数。1 = 串行（默认，行为与历史完全一致）；0 = 自动取 cpu-1；
    # >1 = 指定进程数。逐股打分互不依赖，因此并行结果与串行**逐位相同**
    # （有 tests/test_parallel_scoring.py 断言）。冻结的 strict/as_of 证据路径
    # 拒绝并行：窗口本来就只有十几个交易日，没有收益，且不应给出证据的路径增加活动部件。
    workers: int = 1
    # CHK-1: 与线上 features_for 对齐的事件半衰期衰减。默认 False 保持回测硬30天窗旧口径;
    # True 时在同一回看窗内按 EVENT_HALF_LIFE 相对信号日 t 衰减(衰减后|w|<0.05丢弃)。
    event_decay: bool = False
    # 事件源必须显式钉住才能做严格 qeval，防止不同历史窗静默使用不同特征集合。
    event_sources: tuple[str, ...] | list[str] | None = None
    strict_event_coverage: bool = False
    # 严格快照回放：只在“同日 PIT + 同日事件”两份快照均有 closed/audit
    # sidecar 时打分；信号日改为这些真实快照日，绝不回退当前股票池或全局事件表。
    # 输出仍可能因历史价格缓存缺失而 survivorship_limited，此时只能做诊断，
    # valid_for_inference=false，不得用于参数选择或晋级。
    strict_pit_replay: bool = False
    # 实际命中的事件缓存路径，供 qeval 组合内容指纹精确绑定本次输入。
    _events_cache_path: Path | None = field(default=None, init=False, repr=False)
    _event_lineage_report: dict = field(default_factory=dict, init=False, repr=False)
    _strict_replay_audit: dict = field(default_factory=dict, init=False, repr=False)
    _universe_load_issues: dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _required_index_bars(self) -> int:
        """按请求窗口推算需要多少根沪深300 bar。

        `fetch_index_daily` 的 `bars` 只是客户端尾部截取(源返回全史), 放大不增加
        请求次数。返回值不低于 ``DEFAULT_INDEX_BARS``, 因此 months<=~28 的既有窗口
        逐 bar 结果不变; 更长的窗口不再被静默截短。
        """
        if self.start_date is not None:
            span_days = (
                pd.Timestamp.today().normalize() - pd.Timestamp(self.start_date)
            ).days
        else:
            span_days = int(self.months * 30.5)
        needed = (
            int(max(span_days, 0) / 365.0 * TRADING_DAYS_PER_YEAR) + INDEX_BARS_MARGIN
        )
        return max(DEFAULT_INDEX_BARS, needed)

    # ---------------- 数据准备 ----------------

    def _load_universe(self, only: frozenset | set | None = None) -> dict[str, pd.DataFrame]:
        """加载本地日线池。

        `only` 非 None 时只加载该子集（并行分片用）。仍然按 sorted(glob) 顺序遍历，
        因此分片内部的相对顺序与全量加载一致——拼回去以后 rows 的插入顺序不变。
        """
        folder = Path(self.store.root) / "ashare"
        out: dict[str, pd.DataFrame] = {}
        self._universe_load_issues = {}
        for f in sorted(folder.glob("*_1d.parquet")):
            sym = f.stem.rsplit("_", 1)[0]
            if only is not None and sym not in only:
                continue
            if ashare.board_of(sym) == "北交所":
                self._universe_load_issues[sym] = "excluded_board"
                continue
            try:
                df = pd.read_parquet(f)
            except Exception as exc:  # noqa: BLE001 - classified for strict audit
                self._universe_load_issues[sym] = f"read_failed:{type(exc).__name__}"
                continue
            if df is None or df.empty:
                self._universe_load_issues[sym] = "empty_history"
                continue
            if not {"close", "volume"}.issubset(df.columns):
                self._universe_load_issues[sym] = "missing_required_columns"
                continue
            try:
                df = df.copy()
                df.index = pd.to_datetime(df.index).normalize()
                if df.index.hasnans:
                    raise ValueError("history index contains NaT")
                df = df[~df.index.duplicated(keep="last")].sort_index()
            except (TypeError, ValueError):
                self._universe_load_issues[sym] = "invalid_datetime_index"
                continue
            # Keep valid short-history IPO files in memory.  The exact signal-
            # date gate lives in _score_date and uses the same 120-bar contract
            # as the daily screener.  This lets strict audit distinguish
            # "file missing" from "listed too recently to score".
            out[sym] = df
        return out

    def _strict_price_coverage_row(
        self,
        signal_day: pd.Timestamp,
        passed: frozenset,
        universe: dict[str, pd.DataFrame],
        *,
        complete_forward_horizon: bool,
    ) -> dict:
        """Classify strict PIT price coverage without treating IPO age as loss.

        Missing/corrupt price files remain hard blockers.  A valid file whose
        signal-date prefix has fewer than the scorer's required bars is a
        deterministic structural exclusion, matching the live scorer; it is
        reported but never relabelled as a missing source.
        """
        groups: dict[str, list[str]] = {
            "eligible_for_scoring": [],
            "insufficient_lookback": [],
            "not_listed_as_of": [],
            "stale_as_of": [],
            "excluded_board": [],
            "missing_price_file": [],
            "invalid_price_history": [],
        }
        day = pd.Timestamp(signal_day).normalize()
        for sym in sorted(str(s) for s in passed):
            df = universe.get(sym)
            if df is None:
                issue = self._universe_load_issues.get(sym)
                if issue == "excluded_board":
                    groups["excluded_board"].append(sym)
                elif issue:
                    groups["invalid_price_history"].append(sym)
                else:
                    groups["missing_price_file"].append(sym)
                continue
            i = int(df.index.searchsorted(day, side="right"))
            if i <= 0:
                groups["not_listed_as_of"].append(sym)
                continue
            if i < MIN_TECHNICAL_HISTORY_BARS:
                groups["insufficient_lookback"].append(sym)
                continue
            last_bar = pd.Timestamp(df.index[i - 1]).normalize()
            if self.max_stale_days and (day - last_bar).days > self.max_stale_days:
                groups["stale_as_of"].append(sym)
                continue
            groups["eligible_for_scoring"].append(sym)

        n_total = len(passed)
        missing = len(groups["missing_price_file"])
        invalid = len(groups["invalid_price_history"])
        usable_files = n_total - missing - invalid
        structural = sum(
            len(groups[key])
            for key in (
                "insufficient_lookback", "not_listed_as_of",
                "stale_as_of", "excluded_board",
            )
        )
        eligible = len(groups["eligible_for_scoring"])
        return {
            "date": str(day.date()),
            "pit_symbols": n_total,
            # Backward-compatible names now mean genuinely usable price files,
            # not the old arbitrary >=160-bar loader membership.
            "price_histories": usable_files,
            "coverage": round(usable_files / n_total, 6) if n_total else 0.0,
            "missing_price_histories": missing + invalid,
            "missing_price_files": missing,
            "invalid_price_histories": invalid,
            "eligible_for_scoring": eligible,
            "scoring_coverage": round(eligible / n_total, 6) if n_total else 0.0,
            "structural_exclusions": structural,
            "min_scoring_bars": MIN_TECHNICAL_HISTORY_BARS,
            "complete_forward_horizon": complete_forward_horizon,
            "excluded_symbols": {
                key: values
                for key, values in groups.items()
                if key != "eligible_for_scoring" and values
            },
        }

    def _load_pit_snapshots(self) -> list[tuple[pd.Timestamp, frozenset]]:
        """P0-A: 加载 PIT 快照(data/pit/spot_YYYYMMDD.parquet)。

        返回按日期升序的 [(snapshot_date, passed_symbols), ...], passed_symbols =
        当日 passed_risk_filter=True 的股票集合(=当时真实可交易的池子)。
        回测据此按信号日"当时的池子"选股, 而非"今天还活着"的池子。
        """
        folder = Path(self.store.root) / "pit"
        if not folder.exists():
            return []
        snaps: list[tuple[pd.Timestamp, frozenset]] = []
        for f in sorted(folder.glob("spot_*.parquet")):
            datestr = f.stem.split("_", 1)[-1]
            try:
                d = pd.Timestamp(datetime.strptime(datestr, "%Y%m%d"))
            except ValueError:
                continue
            try:
                df = pd.read_parquet(f, columns=["symbol", "passed_risk_filter"])
            except Exception:
                continue
            passed = frozenset(df.loc[df["passed_risk_filter"].astype(bool), "symbol"].astype(str))
            if passed:
                snaps.append((d, passed))
        snaps.sort(key=lambda x: x[0])
        return snaps

    @staticmethod
    def _sha256_file(path: Path) -> str:
        """委托给 quantbox.core.hashing（唯一实现）。"""
        return _shared_sha256_file(path)

    @staticmethod
    def _verify_replay_sidecar(
        path: Path, *, dataset: str, date_compact: str,
    ) -> tuple[dict | None, str | None]:
        if path.is_symlink() or not path.is_file():
            return None, "data_file_missing_or_symlink"
        side = sidecar_path(path)
        if side.is_symlink() or not side.is_file():
            return None, "audit_sidecar_missing_or_symlink"
        try:
            meta = json.loads(side.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None, "audit_sidecar_invalid_json"
        if not isinstance(meta, dict):
            return None, "audit_sidecar_not_object"
        if meta.get("dataset") != dataset:
            return None, "audit_sidecar_dataset_mismatch"
        if str(meta.get("date")) != date_compact:
            return None, "audit_sidecar_date_mismatch"
        if meta.get("closed") is not True or meta.get("audit_passed") is not True:
            return None, "snapshot_not_closed_or_audited"
        return meta, None

    def _load_strict_replay_inputs(
        self,
    ) -> tuple[list[tuple[pd.Timestamp, frozenset]], dict[pd.Timestamp, pd.DataFrame]]:
        """Load exact-date audited PIT/event pairs for diagnostic replay."""
        root = Path(self.store.root)
        pit_dir = root / "pit"
        audits: list[dict] = []
        # 事件权重与信号日无关: 原来在每个快照日重算一遍, 且被 lambda 捕获成
        # 循环变量(ruff B023)。这里提到循环外, 行为不变、少一次重复计算。
        event_weights_map = effective_weights(
            self.event_weights,
            use_calibrated=self.event_weights is None,
        )
        snapshots: list[tuple[pd.Timestamp, frozenset]] = []
        event_frames: dict[pd.Timestamp, pd.DataFrame] = {}
        if not pit_dir.is_dir():
            self._strict_replay_audit = {
                "status": "blocked", "accepted_dates": [],
                "dates": [], "reason": "pit_directory_missing",
            }
            return snapshots, event_frames

        for pit_path in sorted(pit_dir.glob("spot_*.parquet")):
            date_compact = pit_path.stem.split("_", 1)[-1]
            row = {
                "date": date_compact,
                "status": "rejected",
                "reasons": [],
                "pit_path": pit_path.relative_to(root).as_posix(),
            }
            try:
                signal_day = pd.Timestamp(datetime.strptime(date_compact, "%Y%m%d"))
            except ValueError:
                row["reasons"].append("invalid_pit_filename_date")
                audits.append(row)
                continue

            pit_meta, pit_error = self._verify_replay_sidecar(
                pit_path, dataset="ashare_pit", date_compact=date_compact,
            )
            if pit_error:
                row["reasons"].append(f"pit:{pit_error}")

            event_path = root / "events" / "daily" / f"{date_compact}.parquet"
            row["event_path"] = event_path.relative_to(root).as_posix()
            event_meta = None
            if self.with_events:
                event_meta, event_error = self._verify_replay_sidecar(
                    event_path, dataset="ashare_events", date_compact=date_compact,
                )
                if event_error:
                    row["reasons"].append(f"events:{event_error}")

            if row["reasons"]:
                audits.append(row)
                continue

            try:
                pit_df = pd.read_parquet(
                    pit_path, columns=["symbol", "passed_risk_filter"],
                )
            except Exception as exc:  # noqa: BLE001 - audit records type only
                row["reasons"].append(f"pit:read_failed:{type(exc).__name__}")
                audits.append(row)
                continue
            passed = frozenset(
                pit_df.loc[
                    pit_df["passed_risk_filter"].astype(bool), "symbol",
                ].astype(str)
            )
            if not passed:
                row["reasons"].append("pit:empty_passed_universe")
                audits.append(row)
                continue

            events = pd.DataFrame()
            if self.with_events:
                try:
                    events = pd.read_parquet(event_path)
                except Exception as exc:  # noqa: BLE001
                    row["reasons"].append(f"events:read_failed:{type(exc).__name__}")
                    audits.append(row)
                    continue
                required = {"key", "symbol", "date", "known_at"}
                if not required.issubset(events.columns):
                    row["reasons"].append(
                        f"events:missing_columns:{','.join(sorted(required-set(events.columns)))}"
                    )
                    audits.append(row)
                    continue
                events = events.copy()
                events["weight"] = events["key"].map(
                    lambda key: event_weights_map.get(key, 0.0)
                )
                events = events[events["weight"] != 0].copy()

            row.update({
                "status": "accepted",
                "reasons": [],
                "pit_sha256": self._sha256_file(pit_path),
                "pit_sidecar_sha256": self._sha256_file(sidecar_path(pit_path)),
                "pit_rows": int((pit_meta or {}).get("row_count") or len(pit_df)),
                "passed_symbols": len(passed),
            })
            if self.with_events:
                row.update({
                    "event_sha256": self._sha256_file(event_path),
                    "event_sidecar_sha256": self._sha256_file(sidecar_path(event_path)),
                    "event_rows": int((event_meta or {}).get("row_count") or len(events)),
                })
                event_frames[signal_day] = events
            snapshots.append((signal_day, passed))
            audits.append(row)

        accepted = [r["date"] for r in audits if r["status"] == "accepted"]
        self._strict_replay_audit = {
            "status": "ready" if accepted else "blocked",
            "accepted_dates": accepted,
            "dates": audits,
            "exact_date_only": True,
            "fallback_to_current_universe": False,
            "event_input": "audited_daily_snapshot" if self.with_events else "disabled",
            "diagnostic_only": True,
        }
        snapshots.sort(key=lambda x: x[0])
        return snapshots, event_frames

    @staticmethod
    def _pit_set_for(snaps: list[tuple[pd.Timestamp, frozenset]], t: pd.Timestamp,
                     max_age_days: int = DEFAULT_PIT_MAX_AGE_DAYS) -> frozenset | None:
        """返回最近且未陈旧的 PIT 集合；只看 <=t，超过 max_age 则退回无覆盖。"""
        chosen: frozenset | None = None
        chosen_date: pd.Timestamp | None = None
        for d, passed in snaps:
            if d <= t:
                chosen = passed
                chosen_date = d
            else:
                break
        if (chosen is not None and chosen_date is not None and max_age_days
                and (pd.Timestamp(t) - chosen_date).days > max_age_days):
            return None
        return chosen

    @staticmethod
    def _strict_signal_days(
        calendar: pd.DatetimeIndex,
        snapshot_dates: set[pd.Timestamp],
        forward_trading_days: int,
    ) -> list[pd.Timestamp]:
        """Return exact snapshot dates whose full forward window is observable.

        A partial window must never be relabelled as a T+N result.  In strict
        replay there is no nearest-date or current-universe fallback.
        """
        positions = {pd.Timestamp(day): i for i, day in enumerate(calendar)}
        exact_dates = {pd.Timestamp(day) for day in snapshot_dates}
        return [
            pd.Timestamp(day)
            for day in calendar
            if pd.Timestamp(day) in exact_dates
            and positions[pd.Timestamp(day)] + forward_trading_days < len(calendar)
        ]

    @staticmethod
    def _strict_scored_symbol_gate(
        signal_days: list[pd.Timestamp],
        scored_by_day: dict[pd.Timestamp, pd.DataFrame],
    ) -> dict:
        """Audit the frozen minimum cross-section without changing scores."""
        observed = {
            str(day.date()): len(scored_by_day.get(day, pd.DataFrame()))
            for day in signal_days
        }
        failed_dates = [
            date for date, count in observed.items()
            if count < MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION
        ]
        applicable = bool(signal_days)
        return {
            "policy_id": STRICT_REPLAY_SCORED_SYMBOL_POLICY_ID,
            "minimum_scored_symbols": MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION,
            "reference_top_n": SCORED_CROSS_SECTION_REFERENCE_TOP_N,
            "minimum_candidate_width_multiple": (
                SCORED_CROSS_SECTION_MIN_WIDTH_MULTIPLE
            ),
            "basis": (
                "minimum_scored_symbols = reference_top_n * "
                "minimum_candidate_width_multiple"
            ),
            "purpose": "data_quality_fail_closed_not_alpha_parameter",
            "parameter_tunable": False,
            "applicable": applicable,
            "passed": applicable and not failed_dates,
            "blocker": (
                STRICT_REPLAY_SCORED_SYMBOL_BLOCKER if failed_dates else None
            ),
            "observed_by_date": observed,
            "failed_dates": failed_dates,
        }

    def _load_events(self) -> pd.DataFrame:
        """历史事件表(key, symbol, date, weight)。

        优先读 data/events/hist_events.parquet 深史(backfill-events 产出);
        不足时回退当日浅缓存 / event_study 现场采集。全部落 store.root(=DATA_DIR)。

        as_of=end_date: 多窗口审计回滚到历史锚点时, 必须按该窗末端裁事件,
        否则会按「今天」裁掉更早事件, 深史窗出现假 0 笔(轮43诊断)。
        """
        from quantbox.data.event_history import load_events_for_backtest

        df, path = load_events_for_backtest(
            self.months + 3,
            data_root=Path(self.store.root),
            # as_of 截断也必须作用于事件源: 否则价格截到 as_of、事件却截到"今天",
            # 同一个冻结窗口会随时间产生不同结果。
            as_of=self.end_date if self.end_date is not None else self.as_of,
            allow_collect=True,
            verbose=self.verbose,
            sources=self.event_sources,
            strict_coverage=self.strict_event_coverage,
        )
        self._events_cache_path = path
        self._event_lineage_report = dict(df.attrs.get("lineage_report") or {})
        W = effective_weights(
            self.event_weights,
            use_calibrated=self.event_weights is None,
        )
        df = df.copy()
        df["weight"] = df["key"].map(lambda k: W.get(k, 0.0))
        df = df[df["weight"] != 0]
        self._log(f"历史事件(权重非零): {len(df)} 条 <- {Path(path).name}")
        return df

    @staticmethod
    def _known_at_mask(ev: pd.DataFrame, t: pd.Timestamp) -> pd.Series:
        """只允许信号日当时已知的事件；无 known_at 的解禁回填一律不可用。"""
        if "known_at" in ev.columns:
            known = pd.to_datetime(ev["known_at"], errors="coerce")
            return known.notna() & (known <= pd.Timestamp(t))
        is_release = ev["key"].astype(str).str.startswith("release")
        # 兼容旧单测/调用：普通公告类 date 即可知日；解禁生效日不能反推公告日。
        known = pd.to_datetime(ev["date"], errors="coerce")
        return ~is_release & known.notna() & (known <= pd.Timestamp(t))

    @staticmethod
    def _event_scores_at(
        ev: pd.DataFrame, t: pd.Timestamp, *, decay: bool = False,
    ) -> pd.Series:
        """信号日t的事件分: 常规事件回看30天, 解禁看未来45天。

        decay=True 时按 EVENT_HALF_LIFE 相对 t 衰减(与线上 features_for 对齐, CHK-1)。
        """
        if ev is None or ev.empty:
            return pd.Series(dtype=float)
        ev = ev[ScreenBacktest._known_at_mask(ev, t)].copy()
        if ev.empty:
            return pd.Series(dtype=float)
        is_rel = ev["key"].str.startswith("release")
        past = ev[~is_rel & (ev["date"] <= t) & (ev["date"] > t - pd.Timedelta(days=LOOKBACK_EVENT_DAYS))]
        fut = ev[is_rel & (ev["date"] > t) & (ev["date"] <= t + pd.Timedelta(days=LOOKFWD_RELEASE_DAYS))]
        both = pd.concat([past, fut])
        if both.empty:
            return pd.Series(dtype=float)
        if not decay:
            return both.groupby("symbol")["weight"].sum()
        from quantbox.data.events import EVENT_HALF_LIFE

        days = (pd.Timestamp(t) - both["date"]).dt.days.clip(lower=0)
        factors = []
        for key, d in zip(both["key"].tolist(), days.tolist()):
            hl = EVENT_HALF_LIFE.get(key)
            if hl is None or d <= 0:
                factors.append(1.0)
            else:
                factors.append(float(0.5 ** (d / hl)))
        both = both.assign(_w=both["weight"].to_numpy() * factors)
        both = both[both["_w"].abs() >= 0.05]
        if both.empty:
            return pd.Series(dtype=float)
        return both.groupby("symbol")["_w"].sum()

    @staticmethod
    def _event_cats_at(
        ev: pd.DataFrame, t: pd.Timestamp, *, decay: bool = False,
    ) -> pd.Series:
        """信号日t每只股票的主导事件类别(权重绝对值最大的 key 的类别)。

        点2 同源: 回测 _pick 的 B2 单类占比约束需要"主导类别", 与线上 _build_smart_track
        经由 research.smart_money.KEY_CATEGORY / dominant_category 同源。事件窗口口径与
        _event_scores_at 完全一致(常规回看30天, 解禁看未来45天)。
        """
        if ev is None or ev.empty:
            return pd.Series(dtype=object)
        ev = ev[ScreenBacktest._known_at_mask(ev, t)].copy()
        if ev.empty:
            return pd.Series(dtype=object)
        is_rel = ev["key"].str.startswith("release")
        past = ev[~is_rel & (ev["date"] <= t) & (ev["date"] > t - pd.Timedelta(days=LOOKBACK_EVENT_DAYS))]
        fut = ev[is_rel & (ev["date"] > t) & (ev["date"] <= t + pd.Timedelta(days=LOOKFWD_RELEASE_DAYS))]
        both = pd.concat([past, fut])
        if both.empty:
            return pd.Series(dtype=object)
        if decay:
            from quantbox.data.events import EVENT_HALF_LIFE

            days = (pd.Timestamp(t) - both["date"]).dt.days.clip(lower=0)
            factors = []
            for key, d in zip(both["key"].tolist(), days.tolist()):
                hl = EVENT_HALF_LIFE.get(key)
                if hl is None or d <= 0:
                    factors.append(1.0)
                else:
                    factors.append(float(0.5 ** (d / hl)))
            both = both.assign(weight=both["weight"].to_numpy() * factors)
            both = both[both["weight"].abs() >= 0.05]
            if both.empty:
                return pd.Series(dtype=object)
        both = both.assign(_absw=both["weight"].abs())
        idxmax = both.groupby("symbol")["_absw"].idxmax()
        top = both.loc[idxmax]
        return pd.Series(
            [KEY_CATEGORY.get(k, "") for k in top["key"]],
            index=top["symbol"].tolist(),
        )

    # ---------------- 打分 ----------------

    def _score_date(
        self,
        universe: dict[str, pd.DataFrame],
        t: pd.Timestamp,
        index_close_upto: pd.Series,
        ev_scores: pd.Series,
        pit_set: frozenset | None = None,
        ev_cats: pd.Series | None = None,
        industry_map: dict[str, str] | None = None,
    ) -> pd.DataFrame:
        """信号日t对全池打分。返回DataFrame(index=symbol): tech, event, combined, ma60, close

        pit_set 非 None 时只对该集合内的股票打分(PIT 池, 消除幸存者偏差); None 退回全池。
        ev_cats/industry_map 供 smart/smart_regime 的 B2/B3 多样性约束(点2 同源, 与线上共用
        research.smart_money 的选股逻辑); 缺失时退化为无多样性约束(与旧回测口径一致)。

        逐股循环已抽到 `_score_symbol_rows`, 组装抽到 `_assemble_scored`: 并行打分路径
        必须与串行走**同一份组装代码**, 且 rows 的插入顺序必须一致——
        `DataFrame.from_dict(orient="index")` 保留插入顺序, 顺序一变下游 `_pick`
        的同分次序就可能不同。
        """
        rows = self._score_symbol_rows(
            universe, t, index_close_upto, ev_scores,
            pit_set=pit_set, ev_cats=ev_cats, industry_map=industry_map,
        )
        return self._assemble_scored(rows)

    def _score_days_parallel(
        self,
        universe: dict[str, pd.DataFrame],
        day_inputs: list[dict],
        industry_map: dict[str, str] | None,
        workers: int,
    ) -> dict:
        """按 symbol 分片并行打分，再按分片顺序拼回。

        分片是"父进程 universe 顺序"的连续切片，拼回时按同一顺序 update，
        因此 rows 的插入顺序与串行完全一致（顺序会影响 `_pick` 的同分次序）。
        """
        from concurrent.futures import ProcessPoolExecutor, as_completed

        symbols = list(universe.keys())
        if not symbols or not day_inputs:
            return {d["t"]: self._assemble_scored({}) for d in day_inputs}
        workers = min(workers, len(symbols))
        size = -(-len(symbols) // workers)  # ceil
        chunks = [symbols[i:i + size] for i in range(0, len(symbols), size)]
        base = {
            "data_root": str(self.store.root),
            "min_price": self.min_price,
            "min_amount": self.min_amount,
            "max_pct_60d": self.max_pct_60d,
            "max_stale_days": self.max_stale_days,
            "industry_map": industry_map,
            "days": day_inputs,
        }
        self._log(
            f"并行打分: {len(chunks)} 个进程 x {size} 只票 x {len(day_inputs)} 个信号日"
        )
        partials: list[dict] = [None] * len(chunks)  # type: ignore[list-item]
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            futures = {
                pool.submit(_score_chunk_worker, {**base, "symbols": chunk}): i
                for i, chunk in enumerate(chunks)
            }
            done = 0
            for fut in as_completed(futures):
                partials[futures[fut]] = fut.result()
                done += 1
                if self.verbose:
                    self._log(f"  分片完成 {done}/{len(chunks)}")
        out: dict = {}
        for day in day_inputs:
            merged: dict = {}
            for part in partials:  # 按分片顺序合并 -> 与串行同序
                merged.update(part.get(day["key"], {}))
            out[day["t"]] = self._assemble_scored(merged)
        return out

    @staticmethod
    def _assemble_scored(rows: dict) -> pd.DataFrame:
        """rows -> DataFrame(+combined)。串行与并行共用，保证口径唯一。"""
        out = pd.DataFrame.from_dict(rows, orient="index")
        if not out.empty:
            out["combined"] = out["tech"] + out["event"] * EVENT_WEIGHT
        return out

    def _score_symbol_rows(
        self,
        universe: dict[str, pd.DataFrame],
        t: pd.Timestamp,
        index_close_upto: pd.Series,
        ev_scores: pd.Series,
        pit_set: frozenset | None = None,
        ev_cats: pd.Series | None = None,
        industry_map: dict[str, str] | None = None,
    ) -> dict:
        """纯逐股循环: 每个 symbol 只依赖自己的窗口 + 共享只读查表, 因此可按 symbol 分片并行。"""
        rows = {}
        for sym, df in universe.items():
            if pit_set is not None and sym not in pit_set:
                continue
            i = int(df.index.searchsorted(t, side="right"))
            if i < MIN_TECHNICAL_HISTORY_BARS:
                continue
            # 陈旧/退市守卫: 最后一根 bar 距 t 太远 → 已退市/长期停牌, 当日不可交易, 跳过
            # (否则会用陈旧收盘价打分并在 _simulate 里"成交", 制造前视)。
            if self.max_stale_days and (t - df.index[i - 1]).days > self.max_stale_days:
                continue
            win = df.iloc[max(0, i - 260):i]
            close = float(win["close"].iloc[-1])
            if close < self.min_price:
                continue
            # 成交额(元): 东财源有amount列; 腾讯源用 手*100*价 近似
            if "amount" in win.columns and pd.notna(win["amount"].iloc[-1]):
                amt = float(win["amount"].tail(5).mean())
            else:
                amt = float((win["volume"].tail(5) * 100 * win["close"].tail(5)).mean())
            if amt < self.min_amount:
                continue
            if len(win) >= 61:
                # 本地缓存存在长期停牌被源写成 close=0 的历史段(实测 2 只票共 206 行,
                # 分别在 2018-10 与 2019-06)。旧代码直接相除, 窗口一旦回溯到那几段就
                # ZeroDivisionError 让整个回测崩掉——只取 600 根 bar(≈2.4 年)时永远
                # 碰不到, 属于被短窗口掩盖的 landmine。基准价不可用时无法评估追高门,
                # 按保守口径排除该股当日(宁可少选一只, 不可放进一只没过门的票)。
                base60 = float(win["close"].iloc[-61])
                if not base60 > 0:
                    continue
                ret60 = close / base60 - 1
                if ret60 > self.max_pct_60d:
                    continue
            try:
                score, reasons, feats = AShareScreener.score_technical(
                    win.tail(250), index_close=index_close_upto
                )
            except Exception:
                continue
            if score <= -1e8:
                continue
            tech = score if reasons else min(score, 0.0)
            smart_vol = float(win["close"].pct_change().tail(20).std()) if len(win) >= 21 else None
            rows[sym] = {
                "tech": tech,
                "event": float(ev_scores.get(sym, 0.0)),
                "close": close,
                "ma60": feats.get("ma60", close),
                "pos": feats.get("pos_250d", 0.5),
                "mom5": feats.get("mom5", 0.0),
                # 点2 Tier2: 与每日榜单完全一致的近20日收益波动率，供共享目标权重公式。
                "volatility": (
                    round(smart_vol, 4)
                    if smart_vol is not None and pd.notna(smart_vol)
                    else None
                ),
                # 点2 同源: B2/B3 多样性约束用(缺失时为空串 → 该股不受约束)
                "cat": str(ev_cats.get(sym, "")) if ev_cats is not None else "",
                "industry": str((industry_map or {}).get(sym, "")),
            }
        return rows

    @staticmethod
    def _pick(scored: pd.DataFrame, config: str, top_n: int,
              index_close_upto: pd.Series | None = None) -> list[str]:
        if scored.empty:
            return []
        if config == "tech":
            pool = scored[scored["tech"] > 0].sort_values("tech", ascending=False)
        elif config == "event":
            pool = scored[(scored["event"] >= SMART_MIN_EVENT) & (scored["close"] >= scored["ma60"] * SMART_MA60_TOL)]
            pool = pool.sort_values("event", ascending=False)
        elif config in ("smart", "smart_regime"):
            # 点2 同源: 聪明钱榜的过滤/排序/多样性约束全部走共享 research.smart_money
            # (与线上 _build_smart_track 同一套纯函数)。排序键=原始 event_score,
            # B2 单类占比上限 + B3 每行业上限 + 回填, 与实盘完全一致。
            # smart_regime: risk_off 时目标持仓清空(B4: 空头期空仓)
            if config == "smart_regime" and index_close_upto is not None:
                from quantbox.research.regime import detect as _detect_regime
                rg = _detect_regime(index_close_upto)
                if rg.get("state") == "risk_off":
                    return []  # 空头期空仓
            has_cat = "cat" in scored.columns
            has_ind = "industry" in scored.columns
            cands = [
                SmartCandidate(
                    symbol=str(sym),
                    event_score=float(r["event"]),
                    above_ma60=bool(r["close"] >= r["ma60"] * SMART_MA60_TOL),
                    pos_250d=float(r["pos"]),
                    mom5=float(r["mom5"]),
                    dominant_cat=(str(r["cat"]) if has_cat and pd.notna(r["cat"]) else ""),
                    industry=(str(r["industry"]) if has_ind and pd.notna(r["industry"]) else ""),
                )
                for sym, r in scored.iterrows()
            ]
            return select_smart_symbols(cands, top_n)
        else:
            pool = scored[scored["tech"] > 0].sort_values("combined", ascending=False)
        return pool.head(top_n).index.tolist()

    @staticmethod
    def _target_weights(scored: pd.DataFrame, config: str, top_n: int,
                        index_close_upto: pd.Series | None = None) -> dict[str, float]:
        """信号日目标资产权重；smart 路径与每日榜单共用同一仓位公式。

        非 smart 配置保留历史语义：每个入选标的占 ``1/top_n``，候选不足时留现金。
        smart/smart_regime 用榜内排名×逆波动×regime 的共享建议仓位；后者 risk_off
        时由 `_pick` 返回空目标，和每日榜单 `apply_regime_gate` 的清零完全一致。
        """
        selected = ScreenBacktest._pick(
            scored, config, top_n, index_close_upto=index_close_upto,
        )
        if not selected:
            return {}
        if config not in ("smart", "smart_regime"):
            return {sym: 1.0 / top_n for sym in selected}

        regime_state = None
        if index_close_upto is not None:
            from quantbox.research.regime import detect as _detect_regime
            regime_state = _detect_regime(index_close_upto).get("state")
        rows = []
        for sym in selected:
            r = scored.loc[sym]
            vol = r.get("volatility")
            rows.append({
                "symbol": str(sym),
                # 每日榜单展示/配权前把事件分 round 到 1 位；回测必须逐位复现。
                "score": round(float(r["event"]), 1),
                "volatility": (float(vol) if pd.notna(vol) else None),
                "industry": (str(r.get("industry") or "-") if pd.notna(r.get("industry")) else "-"),
            })
        allocated = allocate_smart_positions(rows, regime_state)
        return {
            str(r["symbol"]): float(r["suggested_pos"]) / 100.0
            for r in allocated if float(r["suggested_pos"]) > 0
        }

    # ---------------- 主流程 ----------------

    def prepare(self) -> dict:
        """数据加载 + 逐信号日打分(run 与 harness 共用, 保证口径一致)。

        返回: {universe, idx_close, calendar, signal_days, scored_by_day}
        """
        universe = self._load_universe()
        self._log(f"股票池: {len(universe)} 只 (本地缓存, 已剔除北交所)")

        # A0: as_of 截断——所有价格数据只保留 <= as_of 的 bar，
        # 保证未来追加数据不改变既有逻辑结果。
        if self.as_of is not None:
            as_of_ts = pd.Timestamp(self.as_of).normalize()
            truncated = 0
            for sym in list(universe.keys()):
                df = universe[sym]
                mask = df.index <= as_of_ts
                if not mask.all():
                    universe[sym] = df[mask].copy()
                    truncated += 1
                if universe[sym].empty:
                    del universe[sym]
            if truncated:
                self._log(f"as_of 截断: {truncated} 只股票价格截断到 <= {as_of_ts.date()}")

        # A0: as_of 路径取更长指数历史，避免“只取最近600根”把冻结窗口裁没。
        # 非 as_of 路径按请求窗口推算所需 bar 数(旧行为固定 600 → 长窗口静默截断)。
        index_bars = (
            AS_OF_INDEX_BARS if self.as_of is not None
            else self._required_index_bars()
        )
        idx_df = ashare.fetch_index_daily("sh000300", bars=index_bars)
        if idx_df.empty:
            raise RuntimeError("沪深300指数不可用")
        idx_close = idx_df["close"]
        # A0: as_of 同时截断指数
        if self.as_of is not None:
            idx_close = idx_close[idx_close.index <= as_of_ts]
            if idx_close.empty:
                raise RuntimeError(
                    f"as_of={as_of_ts.date()} 截断后沪深300无可用bar；"
                    "fail-closed（指数拉取窗口不足以覆盖冻结 as_of）"
                )

        # qeval: 支持显式日期窗口切分; 未指定则退回历史行为(最新交易日往前 months)
        # A0: as_of 设置时 end 默认取 as_of
        end = self.end_date if self.end_date is not None else (
            as_of_ts if self.as_of is not None else idx_close.index[-1]
        )
        start = (
            self.start_date if self.start_date is not None
            else end - pd.Timedelta(days=int(self.months * 30.5))
        )
        calendar = idx_close.index[(idx_close.index >= start) & (idx_close.index <= end)]
        # 普通回测保留旧口径(至少 4 个完整调仓周期)。严格 PIT / as_of 冻结窗口的
        # 充分性由数据门判定(>=5 个独立信号日 + 完整 T+rebalance 前瞻 + >=30 只
        # 可评分/有前向收益), 不能再用 bar 数硬拦: 协议预注册的最低窗口
        # (A2: 2026-07-13~07-28 只有 12 个交易日) 否则根本跑不起来。
        min_calendar_bars = (
            self.rebalance_days + 2
            if (self.strict_pit_replay or self.as_of is not None)
            else self.rebalance_days * 4
        )
        if len(calendar) < min_calendar_bars:
            raise RuntimeError(
                f"回测窗口过短: {len(calendar)} 个交易日 < 最少 {min_calendar_bars} "
                f"({start.date()} ~ {end.date()})"
            )

        # 窗口覆盖 fail-closed: 指数历史必须真的回溯到请求的 start。旧行为是悄悄
        # 返回一个更短的窗口(`--months 48` 实际只跑 2024-01-29 起的 30 个月),
        # 请求与结果不一致却不报错, 与本项目 fail-closed 纪律相违。
        index_window_coverage = {
            "requested_start": str(pd.Timestamp(start).date()),
            "requested_months": int(self.months) if self.start_date is None else None,
            "index_bars_requested": int(index_bars),
            "index_bars_returned": int(len(idx_close)),
            "index_first_bar": str(idx_close.index[0].date()),
            "window_start": str(calendar[0].date()),
            "window_end": str(calendar[-1].date()),
            "trading_days": int(len(calendar)),
        }
        shortfall_days = int((idx_close.index[0] - pd.Timestamp(start)).days)
        if shortfall_days > INDEX_COVERAGE_TOLERANCE_DAYS:
            raise RuntimeError(
                "指数历史不足以覆盖请求窗口: 请求 start="
                f"{index_window_coverage['requested_start']}, 但沪深300首根 bar="
                f"{index_window_coverage['index_first_bar']} "
                f"(取回 {len(idx_close)}/{index_bars} 根, 缺 {shortfall_days} 自然日)。"
                "fail-closed: 不返回一个比请求更短的窗口。请缩小 --months/--start-date, "
                "或确认指数源能提供更长历史。"
            )

        # A0 前置断言: as_of 冻结窗口必须真的被本地日线覆盖。本地缓存落后于窗口末尾时,
        # 旧代码会一路跑到"可评分/前向收益不足"才含糊失败, 看起来像数据质量问题;
        # 实际原因只是没更新行情。指数来自实时拉取, 所以 calendar[-1] 是权威交易日。
        as_of_coverage: dict | None = None
        if self.as_of is not None:
            window_end = calendar[-1]
            latest_local = max(
                (df.index[-1] for df in universe.values() if len(df)), default=None
            )
            on_window_end = sum(
                1 for df in universe.values() if window_end in df.index
            )
            as_of_coverage = {
                "as_of": str(as_of_ts.date()),
                "window_end": str(window_end.date()),
                "latest_local_bar": str(latest_local.date()) if latest_local is not None else None,
                "symbols_with_bar_on_window_end": on_window_end,
                "symbols_total": len(universe),
            }
            if latest_local is None or latest_local < window_end:
                raise RuntimeError(
                    "本地日线未覆盖 as_of 窗口末尾: 最新本地 bar="
                    f"{as_of_coverage['latest_local_bar']}, 窗口末尾={window_end.date()} "
                    f"(as_of={as_of_ts.date()})。先更新全池日线再跑严格回放; "
                    "不要在覆盖不足的缓存上生成证据包。"
                )
        signal_days = list(calendar[:: self.rebalance_days])
        # 最后一个信号日要留出执行+前瞻空间
        signal_days = [t for t in signal_days if t < calendar[-2]]

        strict_event_frames: dict[pd.Timestamp, pd.DataFrame] = {}
        if self.strict_pit_replay:
            if not self.pit_aware:
                raise RuntimeError("strict PIT replay requires pit_aware=true")
            pit_snaps, strict_event_frames = self._load_strict_replay_inputs()
            exact_dates = {d for d, _ in pit_snaps}
            signal_days = self._strict_signal_days(
                calendar, exact_dates, self.rebalance_days,
            )
            if not pit_snaps:
                reason = self._strict_replay_audit.get("reason") or "no eligible exact-date snapshot"
                raise RuntimeError(f"strict PIT replay blocked: {reason}")
            ev_df = pd.DataFrame()
        else:
            pit_snaps = self._load_pit_snapshots() if self.pit_aware else []
            ev_df = self._load_events() if self.with_events else pd.DataFrame()

        self._log(
            f"窗口: {calendar[0].date()} ~ {calendar[-1].date()} | {len(signal_days)} 个调仓日"
            + ("(严格 PIT 精确快照日)" if self.strict_pit_replay
               else f"(每{self.rebalance_days}个交易日)")
        )

        # 点2 同源: 行业映射(B3 每行业上限用, 与线上 industry_of 同源)。
        # 联网失败/离线时退化为空 → 无 B3 约束(与旧回测口径一致, 不阻塞)。
        industry_map: dict[str, str] = {}
        try:
            from quantbox.data.industry import industry_of
            industry_map = industry_of(list(universe.keys())) or {}
            if industry_map:
                self._log(f"行业映射: {len(industry_map)} 只覆盖(B3 每行业上限用)")
        except Exception as exc:  # noqa: BLE001 行业失败不阻塞回测
            self._log(f"  (行业映射失败, 回测无 B3 行业约束: {exc})")

        # P0-A: PIT 快照(信号日按"当时的池子"选股); 普通模式无快照仍会
        # 退回全池并显式标 survivorship_limited。严格模式已在上方加载同日审计快照，
        # 绝不回退。
        if pit_snaps:
            self._log(f"PIT 快照: {len(pit_snaps)} 张 ({pit_snaps[0][0].date()} ~ {pit_snaps[-1][0].date()})")

        # ---- 逐信号日打分 ----
        scored_by_day: dict[pd.Timestamp, pd.DataFrame] = {}
        pit_covered = 0
        strict_price_coverage: list[dict] = []
        strict_map = {d: passed for d, passed in pit_snaps}
        if self.strict_pit_replay:
            for d, passed in pit_snaps:
                strict_price_coverage.append(
                    self._strict_price_coverage_row(
                        d, passed, universe,
                        complete_forward_horizon=d in set(signal_days),
                    )
                )
        # 并行只在普通回测路径开启；strict/as_of 冻结路径固定串行（见 workers 字段注释）。
        parallel_workers = (
            _resolve_worker_count(self.workers)
            if (self.workers != 1 and not self.strict_pit_replay and self.as_of is None)
            else 1
        )
        day_inputs: list[dict] = []
        for n, t in enumerate(signal_days):
            day_events = strict_event_frames.get(t, pd.DataFrame()) if self.strict_pit_replay else ev_df
            ev_scores = (
                self._event_scores_at(day_events, t, decay=self.event_decay)
                if self.with_events else pd.Series(dtype=float)
            )
            ev_cats = (
                self._event_cats_at(day_events, t, decay=self.event_decay)
                if self.with_events else None
            )
            idx_upto = idx_close.loc[:t].tail(80)
            if self.strict_pit_replay:
                pit_set = strict_map.get(t)
                if pit_set is None:
                    raise RuntimeError(
                        f"strict PIT replay invariant failed: no exact snapshot for {t.date()}"
                    )
            else:
                pit_set = self._pit_set_for(
                    pit_snaps, t, self.pit_max_age_days,
                ) if pit_snaps else None
            if pit_set is not None:
                pit_covered += 1
            if parallel_workers > 1:
                day_inputs.append({
                    "key": t.isoformat(),
                    "t": t,
                    "idx_upto": idx_upto,
                    "ev_scores": ev_scores,
                    "ev_cats": ev_cats,
                    "pit_set": pit_set,
                })
                continue
            scored_by_day[t] = self._score_date(
                universe, t, idx_upto, ev_scores, pit_set=pit_set,
                ev_cats=ev_cats, industry_map=industry_map,
            )
            if self.verbose and (n + 1) % 10 == 0:
                self._log(f"  打分进度 {n + 1}/{len(signal_days)}")

        if parallel_workers > 1:
            scored_by_day = self._score_days_parallel(
                universe, day_inputs, industry_map, parallel_workers,
            )

        pit_coverage = round(pit_covered / len(signal_days), 4) if signal_days else 0.0
        if pit_snaps:
            if self.strict_pit_replay:
                self._log(
                    f"严格 PIT 覆盖率: {pit_coverage:.1%} "
                    f"({pit_covered}/{len(signal_days)} 精确快照日; 不回退全池)"
                )
            else:
                self._log(f"PIT 覆盖率: {pit_coverage:.1%} ({pit_covered}/{len(signal_days)} 信号日有当时池子; 其余退回全池并存在幸存者偏差)")

        strict_missing = sum(r["missing_price_histories"] for r in strict_price_coverage)
        strict_scored_gate = self._strict_scored_symbol_gate(
            signal_days, scored_by_day,
        )
        strict_small_scored = strict_scored_gate["failed_dates"]

        # A0: forward returns 覆盖门——每个信号日具有完整 T+rebalance 前向收益的股票>=30
        # 只在 strict 模式下计算，避免普通回测的 O(days×symbols) 开销。
        forward_returns_gate: dict[str, int] = {}
        forward_returns_exact: dict[str, int] = {}
        forward_returns_failed: list[str] = []
        if self.strict_pit_replay:
            cal_pos_fwd = {t: i for i, t in enumerate(calendar)}
            for t in signal_days:
                i = cal_pos_fwd[t]
                j = min(i + self.rebalance_days, len(calendar) - 1)
                t1 = calendar[j]
                scored = scored_by_day.get(t, pd.DataFrame())
                count = 0
                exact = 0
                for sym in scored.index:
                    df = universe.get(sym)
                    if df is None:
                        continue
                    # 与 IC/分层实际使用的 _fwd_ret 同一判据(单一事实来源):
                    # 计得出前向收益才算覆盖。
                    if self._fwd_ret(universe, sym, t, t1) is None:
                        continue
                    count += 1
                    # 诚实附注: 上式允许停牌股用最近一根 bar 顶替; 这里另记
                    # "信号日与结算日都有真 bar"的更严口径, 只报告不改判。
                    if t in df.index and t1 in df.index:
                        exact += 1
                forward_returns_gate[str(t.date())] = count
                forward_returns_exact[str(t.date())] = exact
                if count < MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION:
                    forward_returns_failed.append(str(t.date()))

        strict_blockers = [
            *(["no_snapshot_date_with_complete_forward_horizon"] if not signal_days else []),
            *(["fewer_than_5_independent_snapshot_dates"] if len(signal_days) < 5 else []),
            *(["pit_symbols_missing_price_history"] if strict_missing else []),
            *([strict_scored_gate["blocker"]] if strict_small_scored else []),
            *(["fewer_than_30_forward_returns_on_signal_date"] if forward_returns_failed else []),
        ]
        # portfolio_leg gate is applied in run() after primary-config simulate.
        strict_valid = bool(
            self.strict_pit_replay
            and not strict_blockers
        )
        if self.strict_pit_replay:
            self._strict_replay_audit.update({
                "signal_dates_used": [str(t.date()) for t in signal_days],
                "price_history_coverage": strict_price_coverage,
                "scored_symbols_by_date": strict_scored_gate["observed_by_date"],
                "scored_symbol_gate": strict_scored_gate,
                "forward_returns_gate": {
                    "minimum_forward_returns": MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION,
                    "observed_by_date": forward_returns_gate,
                    "definition": "same_as_fwd_ret_used_by_rank_ic",
                    "exact_bar_on_both_dates_by_date": forward_returns_exact,
                    "exact_bar_note": (
                        "observed_by_date allows a suspended symbol to settle on its "
                        "latest bar <= date, exactly as _fwd_ret does; the exact "
                        "counts are reported for honesty and do not change the gate"
                    ),
                    "failed_dates": forward_returns_failed,
                    "blocker": (
                        "fewer_than_30_forward_returns_on_signal_date"
                        if forward_returns_failed else None
                    ),
                    "parameter_tunable": False,
                    "purpose": "data_quality_fail_closed_not_alpha_parameter",
                },
                "portfolio_legs_gate": {
                    "blocker": STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER,
                    "primary_config": STRICT_REPLAY_PRIMARY_CONFIG,
                    "status": "pending_simulate",
                    "failed_legs": [],
                    "parameter_tunable": False,
                    "purpose": "data_quality_fail_closed_not_alpha_parameter",
                },
                "short_history_policy": {
                    "min_scoring_bars": MIN_TECHNICAL_HISTORY_BARS,
                    "classification": "structural_exclusion_not_missing_source",
                    "shared_with_daily_screener": True,
                    "changes_pit_membership": False,
                },
                "as_of": str(self.as_of.date()) if self.as_of else None,
                "start_date": str(self.start_date.date()) if self.start_date else None,
                "as_of_local_price_coverage": as_of_coverage,
                "valid_for_inference": strict_valid,
                "blockers": strict_blockers,
            })

        return {
            "universe": universe,
            "idx_close": idx_close,
            "calendar": calendar,
            "signal_days": signal_days,
            "scored_by_day": scored_by_day,
            "pit_coverage": pit_coverage,
            "pit_snapshots": len(pit_snaps),
            "index_window_coverage": index_window_coverage,
            # 用户 2026-07-27 选定方案 (b): 不改 known_at 计算口径, 而是让每个引用
            # 事件分的结果都自带口径披露。文件躺在磁盘上没人读不算披露, 所以挂在
            # 结果里; 协议本身不合法时 fail-closed, 不允许"静默地不披露"。
            "event_known_at_disclosure": (
                _event_disclosure() if self.with_events else None
            ),
            "strict_pit_replay": self.strict_pit_replay,
            "strict_replay_audit": dict(self._strict_replay_audit),
        }

    def run(self) -> dict:
        prep = self.prepare()
        universe = prep["universe"]
        idx_close = prep["idx_close"]
        calendar = prep["calendar"]
        signal_days = prep["signal_days"]
        scored_by_day = prep["scored_by_day"]

        # ---- IC与分层 ----
        analytics = self._factor_analytics(universe, calendar, signal_days, scored_by_day)

        # ---- 组合回测 x5(含 smart_regime) ----
        sims = {}
        for config in CONFIGS:
            track_legs = (
                self.strict_pit_replay and config == STRICT_REPLAY_PRIMARY_CONFIG
            )
            sims[config] = self._simulate(
                universe, calendar, signal_days, scored_by_day, config,
                idx_close=idx_close, track_portfolio_legs=track_legs,
            )

        # A0: portfolio leg gate — TopN 目标腿必须有明确成交/结算结果，不得静默丢弃。
        if self.strict_pit_replay:
            primary = sims.get(STRICT_REPLAY_PRIMARY_CONFIG) or {}
            leg_ledger = list(primary.get("portfolio_leg_ledger") or [])
            failed_legs = [
                leg for leg in leg_ledger
                if leg.get("outcome") == "silently_dropped"
            ]
            audit = self._strict_replay_audit
            blockers = list(audit.get("blockers") or [])
            if failed_legs and STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER not in blockers:
                blockers.append(STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER)
            outcome_counts: dict[str, int] = {}
            for leg in leg_ledger:
                key = str(leg.get("outcome"))
                outcome_counts[key] = outcome_counts.get(key, 0) + 1
            unfilled = sum(
                count for outcome, count in outcome_counts.items()
                if outcome not in ("filled", "partial_fill", "already_at_target")
            )
            audit.update({
                "portfolio_legs_gate": {
                    "blocker": (
                        STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER if failed_legs else None
                    ),
                    "primary_config": STRICT_REPLAY_PRIMARY_CONFIG,
                    "status": "failed" if failed_legs else "passed",
                    "legs_total": len(leg_ledger),
                    "outcome_counts": outcome_counts,
                    "unfilled_legs": unfilled,
                    "scope_note": (
                        "every target leg carries an explicit outcome, so this gate "
                        "only fires on an unclassified drop; unfilled legs "
                        "(suspended/limit_up/cash_short/cooldown) are real market "
                        "outcomes and are reported, not blocked"
                    ),
                    "failed_legs": failed_legs,
                    "parameter_tunable": False,
                    "purpose": "data_quality_fail_closed_not_alpha_parameter",
                },
                "blockers": blockers,
                "valid_for_inference": bool(self.strict_pit_replay and not blockers),
            })
            prep["strict_replay_audit"] = dict(audit)

        # ---- B10: 离场规则消融(smart 配置 x 4 离场规则, 验证操作建议止损位) ----
        # none 复用已跑的 sims["smart"]; 其余三个单独跑
        exit_rules = ("none", "ma20", "ma60", "atr2.5")
        exit_ablation = {"none": sims["smart"]["metrics"]}
        for rule in ("ma20", "ma60", "atr2.5"):
            sim = self._simulate(
                universe, calendar, signal_days, scored_by_day, "smart",
                idx_close=idx_close, exit_rule=rule,
            )
            exit_ablation[rule] = sim["metrics"]

        bench = idx_close.loc[calendar[0]:calendar[-1]]
        bench_ret = float(bench.iloc[-1] / bench.iloc[0] - 1)

        price_manifest = None
        price_physical_manifest = None
        if self.as_of is not None:
            from quantbox.research.strict_evidence import (
                build_price_manifest,
                build_price_physical_manifest,
            )
            price_manifest = build_price_manifest(
                universe, as_of=str(self.as_of.date()),
            )
            # 协议要求同时留存 physical SHA(来源可追), 但只有 logical SHA 参与
            # 逻辑绑定: 未来 bar 追加会合法改变 physical SHA。
            price_physical_manifest = build_price_physical_manifest(
                Path(self.store.root) / "ashare", price_manifest.keys(),
            )

        return {
            "window": [str(calendar[0].date()), str(calendar[-1].date())],
            "universe_size": len(universe),
            "signal_days": len(signal_days),
            "rebalance_days": self.rebalance_days,
            "top_n": self.top_n,
            "benchmark_return": bench_ret,
            "analytics": analytics,
            "sims": sims,
            "exit_ablation": exit_ablation,
            "pit_coverage": prep.get("pit_coverage", 0.0),
            "pit_snapshots": prep.get("pit_snapshots", 0),
            "index_window_coverage": prep.get("index_window_coverage", {}),
            "strict_pit_replay": prep.get("strict_pit_replay", False),
            "strict_replay_audit": prep.get("strict_replay_audit", {}),
            "price_manifest": price_manifest,
            "price_physical_manifest": price_physical_manifest,
            "eligible_for_parameter_selection": False,
            "eligible_for_validation": False,
            "eligible_for_holdout": False,
            "eligible_for_promotion": False,
        }

    # ---------------- 因子分析(IC/分层) ----------------

    def _fwd_ret(self, universe: dict, sym: str, t0: pd.Timestamp, t1: pd.Timestamp) -> float | None:
        df = universe[sym]
        i0 = int(df.index.searchsorted(t0, side="right")) - 1
        i1 = int(df.index.searchsorted(t1, side="right")) - 1
        if i0 < 0 or i1 <= i0:
            return None
        c0 = float(df["close"].iloc[i0])
        c1 = float(df["close"].iloc[i1])
        # 停牌段被源写成 close=0 时不能算收益率。返回 None 而不是抛异常: 既有的
        # forward-returns 数据门会把它记成"该股当日无前向收益"(不足 30 只即阻断),
        # 与 fail-closed 口径一致; 也不会静默变成 0% 或 inf 收益混进 IC。
        if not c0 > 0 or not c1 > 0:
            return None
        return float(c1 / c0 - 1)

    def _factor_analytics(self, universe, calendar, signal_days, scored_by_day) -> dict:
        ic_series: dict[str, list[float]] = {c: [] for c in CONFIGS}
        quintile_rets: list[list[float]] = []
        widths: list[int] = []
        thin_days: list[str] = []

        cal_pos = {t: i for i, t in enumerate(calendar)}
        for t in signal_days:
            i = cal_pos[t]
            j = min(i + self.rebalance_days, len(calendar) - 1)
            t1 = calendar[j]
            scored = scored_by_day[t]
            if scored.empty or len(scored) < MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION:
                thin_days.append(str(t.date()))
                continue
            fwd = {}
            for sym in scored.index:
                r = self._fwd_ret(universe, sym, t, t1)
                if r is not None:
                    fwd[sym] = r
            if len(fwd) < MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION:
                thin_days.append(str(t.date()))
                continue
            widths.append(len(fwd))
            fwd_s = pd.Series(fwd)
            sub = scored.loc[fwd_s.index]
            # smart与event共用事件分列, IC只对三个原始因子算
            for c, col in (("combined", "combined"), ("tech", "tech"), ("event", "event")):
                s = sub[col]
                if s.nunique() < 5:
                    continue
                ic = float(s.rank().corr(fwd_s.rank()))
                if pd.notna(ic):
                    ic_series[c].append(ic)
            # 分层(综合分)
            q = pd.qcut(sub["combined"].rank(method="first"), 5, labels=False)
            quintile_rets.append([float(fwd_s[q == k].mean()) for k in range(5)])

        # 排序键与 event 相同的配置: IC 不适用而非未实现(见下方 _ic_stats 说明)
        SHARES_EVENT_RANKING = {"smart": "event", "smart_regime": "event"}

        def _ic_stats(series: list[float], config: str | None = None) -> dict:
            """空序列要说明**为什么**空, 否则 n=0 读起来像"忘了实现"。

            `smart` / `smart_regime` 的排序键就是原始 event 分（`_pick` 里
            `SmartCandidate(event_score=float(r["event"]))`）; 它们额外加的是入场过滤
            (SMART_MIN_EVENT + MA60)、B2 单类上限、B3 每行业上限与 risk_off 闸门。
            那些改变的是**持有哪个子集**, 不改变打分对前向收益的横截面秩相关。
            所以它们没有独立 IC 不是缺口, 而是按构造与 event 的 IC 相同。

            本轮真为此付过代价: 曾把它当"缺 IC 口径"的工程缺口记进冻结协议。
            """
            if not series:
                shares = SHARES_EVENT_RANKING.get(config or "")
                if shares:
                    return {
                        "n": 0,
                        "status": "not_applicable_shares_ranking_key",
                        "shares_ranking_key_with": shares,
                        "why": (
                            "排序键与 " + shares + " 相同; 该配置的差异在入场过滤与"
                            "多样性/regime 约束, 那些不改变横截面秩相关"
                        ),
                    }
                return {"n": 0, "status": "no_usable_period"}
            s = pd.Series(series)
            return {
                "n": int(len(s)),
                "ic_mean": round(float(s.mean()), 4),
                "icir": round(float(s.mean() / s.std()), 2) if s.std() > 0 else None,
                "ic_pos_rate": round(float((s > 0).mean()), 2),
            }

        qdf = pd.DataFrame(quintile_rets, columns=[f"Q{k+1}" for k in range(5)])
        quintiles = {c: round(float(qdf[c].mean()), 4) for c in qdf.columns} if not qdf.empty else {}
        # 横截面宽度诊断: 长窗口回测的早段可能只有一部分股票攒够 120 根 bar
        # (本地缓存存在 2018 与 2024 两个下载 cohort), IC 会由更窄的截面算出。
        # 旧代码静默跳过不足 30 只的信号日, 这里把它显式报出来, 便于判断长窗口
        # 结论有多少来自完整截面。
        cross_section = {
            "periods_used": len(widths),
            "periods_skipped_thin": len(thin_days),
            "skipped_dates": thin_days[:20],
            "width_min": int(min(widths)) if widths else 0,
            "width_median": int(pd.Series(widths).median()) if widths else 0,
            "width_max": int(max(widths)) if widths else 0,
            "min_required": MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION,
        }
        return {
            "ic": {c: _ic_stats(ic_series[c], c) for c in CONFIGS},
            "quintile_fwd_ret": quintiles,  # Q1最低分...Q5最高分, 每期平均前瞻收益
            "cross_section": cross_section,
        }

    # ---------------- 组合模拟 ----------------

    @staticmethod
    def _limit_pct(sym: str) -> float:
        return 0.197 if ashare.board_of(sym) in ("创业板", "科创板") else 0.097

    @staticmethod
    def _exit_triggered(universe, sym: str, t: pd.Timestamp, holdings: dict, rule: str) -> bool:
        """B10: 持仓每日收盘检查离场规则(用截至t的数据, 不含未来)。

        rule: "none"/"ma20"/"ma60"/"atr2.5"
        - ma20/ma60: 收盘跌破对应均线
        - atr2.5: 收盘跌破 (入场以来最高收盘 - 2.5*ATR14), ATR跟踪止损
        """
        df = universe[sym]
        i = int(df.index.searchsorted(t, side="right"))  # 截至 t 的 bar 数(含 t 当天)
        if i < 15:
            return False
        close = float(df["close"].iloc[i - 1])
        if rule == "ma20":
            if i < 20:
                return False
            ma20 = float(df["close"].iloc[i - 20:i].mean())
            return close < ma20
        if rule == "ma60":
            if i < 60:
                return False
            ma60 = float(df["close"].iloc[i - 60:i].mean())
            return close < ma60
        if rule == "atr2.5":
            h = holdings.get(sym)
            if h is None:
                return False
            entry_t = h.get("entry_t")
            if entry_t is None:
                return False
            # 入场以来最高收盘价(含入场日到 t)
            win = df.loc[entry_t:t]
            if win.empty:
                return False
            high = float(win["close"].max())
            # ATR(14): 截至 t 的 14 根
            full = df.iloc[max(0, i - 15):i]
            tr = pd.concat([
                full["high"] - full["low"],
                (full["high"] - full["close"].shift(1)).abs(),
                (full["low"] - full["close"].shift(1)).abs(),
            ], axis=1).max(axis=1)
            atr = float(tr.iloc[1:].mean()) if len(tr) > 1 else 0.0
            if atr <= 0:
                return False
            trail = high - 2.5 * atr
            return close < trail
        return False

    def _simulate(self, universe, calendar, signal_days, scored_by_day, config: str,
                  idx_close: pd.Series | None = None,
                  exit_rule: str = "none",
                  exit_cooldown: int = 5,
                  fees=None,
                  track_portfolio_legs: bool = False) -> dict:
        # qeval 成本压力测试: 传入放大后的 FeeModel; 默认 ASHARE_FEES(行为不变)
        fees = fees if fees is not None else ASHARE_FEES
        slip = fees.slippage_bps / 10_000
        cash = self.cash
        holdings: dict[str, dict] = {}  # sym -> {shares, cost, entry_t}
        last_close: dict[str, float] = {}
        equity_curve: list[tuple[pd.Timestamp, float]] = []
        trades: list[dict] = []
        pending_target: dict[str, float] | None = None
        pending_exits: set[str] = set()  # B10: 离场规则触发待卖(次日开盘执行)
        # B10: exit 后冷却期——被离场规则卖出的股票在 exit_cooldown 个交易日内不重买,
        # 防止"跌破均线卖出→同日调仓又买回"的空转(冷却期默认=周调仓周期5日)
        exit_at: dict[str, int] = {}  # sym -> 被exit卖出时的 calendar 索引 i
        commission_total = 0.0
        signal_set = set(signal_days)
        # A0: TopN 目标腿必须留下明确结果；未分类的 continue 记为 silently_dropped。
        leg_ledger: list[dict] = []
        pending_leg_meta: dict | None = None

        def _bar_at(sym: str, t: pd.Timestamp):
            df = universe[sym]
            i = int(df.index.searchsorted(t))
            if i < len(df.index) and df.index[i] == t:
                return df.iloc[i]
            return None

        for i, t in enumerate(calendar):
            # ---- 1) 执行上一信号日的目标(次日开盘, T+1无未来函数) ----
            # 1a) B10: 先卖离场规则触发的(优先于调仓, 次日开盘执行)
            if pending_exits:
                for sym in list(pending_exits):
                    if sym not in holdings:
                        continue
                    bar = _bar_at(sym, t)
                    if bar is None:
                        continue  # 停牌卖不掉
                    prev = last_close.get(sym, float(bar["open"]))
                    if prev > 0 and float(bar["open"]) / prev - 1 <= -self._limit_pct(sym):
                        continue  # 跌停开盘卖不出, 留在 holdings 下期再试
                    px = float(bar["open"]) * (1 - slip)
                    h = holdings.pop(sym)
                    gross = h["shares"] * px
                    fee = max(gross * fees.commission_rate, fees.min_commission) + gross * fees.stamp_tax_sell
                    cash += gross - fee
                    commission_total += fee
                    # 记录冷却起点: 该 sym 在本期 i 被 exit 卖出, exit_cooldown 个交易日内不重买
                    exit_at[sym] = i
                    trades.append({
                        "symbol": sym, "exit_dt": str(t.date()), "qty": h["shares"],
                        "avg_cost": round(h["cost"], 3), "exit_price": round(px, 3),
                        "pnl": round((px - h["cost"]) * h["shares"] - fee, 2),
                        "pnl_pct": round(px / h["cost"] - 1, 4),
                        "exit_reason": f"exit_rule_{exit_rule}",
                    })
                pending_exits.clear()
            # 1b) 调仓: 按目标资产权重同时缩减/增配已有仓位，而非只给新股等额买入。
            if pending_target is not None:
                target = {
                    str(sym): max(0.0, float(weight))
                    for sym, weight in pending_target.items() if float(weight) > 0
                }
                pending_target = None
                total_weight = sum(target.values())
                if total_weight > 1.0:
                    # 防御性去杠杆：研究配置若错误地产生 >100% 权重，统一按比例归一。
                    target = {sym: weight / total_weight for sym, weight in target.items()}

                leg_outcomes: dict[str, str] = {}

                # 用本次可成交开盘价估算调仓前权益；停牌持仓退回最后收盘价。
                equity_now = cash
                for sym, h in holdings.items():
                    bar = _bar_at(sym, t)
                    mark = float(bar["open"]) if bar is not None else last_close.get(sym, h["cost"])
                    equity_now += h["shares"] * mark

                desired_shares: dict[str, int] = {}
                for sym, weight in target.items():
                    bar = _bar_at(sym, t)
                    if bar is None or float(bar["open"]) <= 0:
                        if track_portfolio_legs:
                            leg_outcomes[sym] = "suspended_no_open_bar"
                        continue
                    desired_shares[sym] = int(equity_now * weight / float(bar["open"]) / 100) * 100

                # 先卖出超出目标的部分（含完全退出），释放现金后再买入不足部分。
                for sym in list(holdings):
                    h = holdings[sym]
                    # 目标内但当日停牌：无法知道/执行目标股数，保留原仓位。
                    if sym in target and sym not in desired_shares:
                        continue
                    desired = desired_shares.get(sym, 0)
                    sell_qty = int(h["shares"] - desired)
                    if sell_qty <= 0:
                        continue
                    bar = _bar_at(sym, t)
                    if bar is None:
                        continue  # 停牌卖不掉, 下期再试
                    prev = last_close.get(sym, float(bar["open"]))
                    if prev > 0 and float(bar["open"]) / prev - 1 <= -self._limit_pct(sym):
                        continue  # 跌停开盘卖不出
                    px = float(bar["open"]) * (1 - slip)
                    gross = sell_qty * px
                    fee = max(gross * fees.commission_rate, fees.min_commission) + gross * fees.stamp_tax_sell
                    cash += gross - fee
                    commission_total += fee
                    remaining = h["shares"] - sell_qty
                    if remaining <= 0:
                        holdings.pop(sym)
                    else:
                        h["shares"] = remaining
                    trades.append({
                        "symbol": sym, "exit_dt": str(t.date()), "qty": sell_qty,
                        "avg_cost": round(h["cost"], 3), "exit_price": round(px, 3),
                        "pnl": round((px - h["cost"]) * sell_qty - fee, 2),
                        "pnl_pct": round(px / h["cost"] - 1, 4),
                        "exit_reason": "target_rebalance",
                        "partial": remaining > 0,
                    })

                # 再按目标补足新股或已有仓位。target 保留排名插入顺序，现金不足时
                # 高排名标的优先；所有成交仍受冷却、涨停、整手和手续费约束。
                for sym in target:
                    current = holdings.get(sym, {}).get("shares", 0)
                    buy_qty = desired_shares.get(sym, current) - current
                    if buy_qty <= 0:
                        if track_portfolio_legs and sym not in leg_outcomes:
                            if sym not in desired_shares:
                                pass  # suspended_no_open_bar already recorded
                            elif desired_shares.get(sym, 0) == 0 and current == 0:
                                leg_outcomes[sym] = "lot_size_zero"
                            elif current >= desired_shares.get(sym, 0):
                                leg_outcomes[sym] = "already_at_target"
                            else:
                                leg_outcomes[sym] = "no_buy_needed"
                        continue
                    ex_i = exit_at.get(sym)
                    if current == 0 and ex_i is not None and i - ex_i < exit_cooldown:
                        if track_portfolio_legs:
                            leg_outcomes[sym] = "exit_cooldown"
                        continue
                    bar = _bar_at(sym, t)
                    if bar is None:
                        if track_portfolio_legs:
                            leg_outcomes[sym] = "suspended_no_open_bar"
                        continue
                    prev = last_close.get(sym)
                    if prev and float(bar["open"]) / prev - 1 >= self._limit_pct(sym):
                        if track_portfolio_legs:
                            leg_outcomes[sym] = "limit_up_unfilled"
                        continue  # 涨停开盘买不进
                    px = float(bar["open"]) * (1 + slip)
                    affordable = int(cash / px / 100) * 100
                    shares = min(buy_qty, affordable)
                    while shares > 0:
                        gross = shares * px
                        fee = max(gross * fees.commission_rate, fees.min_commission)
                        if gross + fee <= cash:
                            break
                        shares -= 100
                    if shares <= 0:
                        if track_portfolio_legs:
                            leg_outcomes[sym] = "cash_short"
                        continue
                    gross = shares * px
                    fee = max(gross * fees.commission_rate, fees.min_commission)
                    cash -= gross + fee
                    commission_total += fee
                    if sym in holdings:
                        h = holdings[sym]
                        old_shares = h["shares"]
                        h["cost"] = (h["cost"] * old_shares + px * shares) / (old_shares + shares)
                        h["shares"] = old_shares + shares
                        if track_portfolio_legs:
                            leg_outcomes[sym] = (
                                "partial_fill" if shares < buy_qty else "filled"
                            )
                    else:
                        holdings[sym] = {"shares": shares, "cost": px, "entry_t": t}
                        if track_portfolio_legs:
                            leg_outcomes[sym] = (
                                "partial_fill" if shares < buy_qty else "filled"
                            )
                    exit_at.pop(sym, None)

                if track_portfolio_legs and pending_leg_meta is not None:
                    for sym in pending_leg_meta["symbols"]:
                        outcome = leg_outcomes.get(sym, "silently_dropped")
                        leg_ledger.append({
                            "signal_date": pending_leg_meta["signal_date"],
                            "exec_date": str(t.date()),
                            "symbol": sym,
                            "outcome": outcome,
                        })
                    pending_leg_meta = None

            # ---- 2) 收盘估值 ----
            for sym in holdings:
                bar = _bar_at(sym, t)
                if bar is not None:
                    last_close[sym] = float(bar["close"])
            # 2b) 退市/长期停牌强制清仓: 持仓股距最后一根 bar 超过 max_stale_days →
            # 按最后已知收盘价平仓。否则退市股停牌卖不掉会一直冻结持有到结束, 不realize
            # 退市损失 → 反而低估幸存者偏差(与回填退市股的初衷相反)。只触发一次(平掉即移除)。
            if self.max_stale_days:
                for sym in list(holdings):
                    df = universe[sym]
                    j = int(df.index.searchsorted(t, side="right"))
                    if j == 0 or (t - df.index[j - 1]).days <= self.max_stale_days:
                        continue
                    h = holdings.pop(sym)
                    px = last_close.get(sym, h["cost"]) * (1 - slip)
                    gross = h["shares"] * px
                    fee = max(gross * fees.commission_rate, fees.min_commission) + gross * fees.stamp_tax_sell
                    cash += gross - fee
                    commission_total += fee
                    trades.append({
                        "symbol": sym, "exit_dt": str(t.date()), "qty": h["shares"],
                        "avg_cost": round(h["cost"], 3), "exit_price": round(px, 3),
                        "pnl": round((px - h["cost"]) * h["shares"] - fee, 2),
                        "pnl_pct": round(px / h["cost"] - 1, 4),
                        "exit_reason": "delisted_or_suspended",
                    })
            # 非持仓的也更新last_close(限价判断用), 只更新目标候选以省时间
            equity = cash + sum(h["shares"] * last_close.get(s, h["cost"]) for s, h in holdings.items())
            equity_curve.append((t, equity))

            # ---- 2.5) B10: 离场规则检查(收盘价触发, 次日开盘执行) ----
            if exit_rule != "none":
                for sym in list(holdings):
                    if self._exit_triggered(universe, sym, t, holdings, exit_rule):
                        pending_exits.add(sym)

            # ---- 3) 信号日收盘生成下期目标 ----
            if t in signal_set:
                scored = scored_by_day[t]
                # 更新候选的last_close供限价判断
                for sym in scored.index:
                    bar = _bar_at(sym, t)
                    if bar is not None:
                        last_close[sym] = float(bar["close"])
                # B4: smart_regime 需要截至信号日的指数判断 risk_off
                idx_upto = idx_close.loc[:t] if idx_close is not None else None
                pending_target = self._target_weights(
                    scored, config, self.top_n, index_close_upto=idx_upto,
                )
                if track_portfolio_legs:
                    pending_leg_meta = {
                        "signal_date": str(t.date()),
                        "symbols": [str(s) for s in pending_target.keys()],
                    }

        eq = pd.Series(dict(equity_curve)).sort_index()
        if track_portfolio_legs and pending_leg_meta is not None:
            # 信号日之后没有可执行日：目标腿没有结算结果，fail-closed。
            for sym in pending_leg_meta["symbols"]:
                leg_ledger.append({
                    "signal_date": pending_leg_meta["signal_date"],
                    "exec_date": None,
                    "symbol": sym,
                    "outcome": "silently_dropped",
                    "detail": "exec_day_missing",
                })
            pending_leg_meta = None
        ret = eq.iloc[-1] / eq.iloc[0] - 1
        days = max((eq.index[-1] - eq.index[0]).days, 1)
        cagr = (1 + ret) ** (365 / days) - 1
        dd = float((eq / eq.cummax() - 1).min())
        daily = eq.pct_change().dropna()
        sharpe = float(daily.mean() / daily.std() * (242 ** 0.5)) if len(daily) > 2 and daily.std() > 0 else 0.0
        wins = [tr for tr in trades if tr["pnl"] > 0]
        result = {
            "equity": eq,
            "trades": trades,
            "metrics": {
                "initial_cash": self.cash,
                "final_equity": round(float(eq.iloc[-1]), 2),
                "total_return": round(float(ret), 4),
                "cagr": round(float(cagr), 4),
                "max_drawdown": round(dd, 4),
                "sharpe": round(sharpe, 2),
                "num_trades": len(trades),
                "win_rate": round(len(wins) / len(trades), 4) if trades else 0.0,
                "total_commission": round(commission_total, 2),
            },
        }
        if track_portfolio_legs:
            result["portfolio_leg_ledger"] = leg_ledger
        return result


def save_report(result: dict, report_dir: str | Path | None = None, panel_config: str = "smart") -> str:
    """把指定配置(默认聪明钱)存成面板可读的回测报告格式, 完整对比结果存JSON。"""
    report_dir = Path(report_dir) if report_dir is not None else REPORTS_DIR
    report_dir.mkdir(exist_ok=True)
    tag = f"screener_ashare_{datetime.now():%Y%m%d_%H%M%S}"

    sim = result["sims"][panel_config]
    sim["equity"].to_csv(report_dir / f"{tag}_equity.csv")
    if sim["trades"]:
        pd.DataFrame(sim["trades"]).to_csv(report_dir / f"{tag}_trades.csv", index=False)

    meta = {
        "tag": tag,
        "strategy": f"screener_{panel_config}_top{result['top_n']}",
        "market": "ashare",
        "symbols": [f"{CONFIG_LABELS[panel_config]} top{result['top_n']}轮动"],
        "timeframe": "1d",
        "params": {
            "config": panel_config,
            "rebalance_days": result["rebalance_days"],
            "top_n": result["top_n"],
            "window": result["window"],
            "benchmark_return": result["benchmark_return"],
        },
        "created_at": datetime.now().isoformat(),
        "metrics": sim["metrics"],
    }
    (report_dir / f"{tag}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    full = {
        "window": result["window"],
        "universe_size": result["universe_size"],
        "signal_days": result["signal_days"],
        "rebalance_days": result["rebalance_days"],
        "top_n": result["top_n"],
        "benchmark_return": result["benchmark_return"],
        "analytics": result["analytics"],
        "configs": {c: result["sims"][c]["metrics"] for c in CONFIGS},
        "exit_ablation": result.get("exit_ablation", {}),
    }
    (report_dir / f"{tag}_full.json").write_text(
        json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return tag


def _score_chunk_worker(payload: dict) -> dict:
    """子进程入口：加载自己那一片 symbol，对所有信号日打分，返回 rows。

    只回传 rows（每股一个小 dict），不回传行情；行情由各子进程自己从 parquet 读，
    避免把父进程 262MB 的 universe pickle 过去（Windows 是 spawn，没有 fork 共享）。
    """
    from quantbox.data.store import DataStore

    bt = ScreenBacktest(
        store=DataStore(root=payload["data_root"]),
        verbose=False,
        min_price=payload["min_price"],
        min_amount=payload["min_amount"],
        max_pct_60d=payload["max_pct_60d"],
        max_stale_days=payload["max_stale_days"],
    )
    universe = bt._load_universe(only=frozenset(payload["symbols"]))
    industry_map = payload["industry_map"]
    out: dict = {}
    for day in payload["days"]:
        out[day["key"]] = bt._score_symbol_rows(
            universe,
            day["t"],
            day["idx_upto"],
            day["ev_scores"],
            pit_set=day["pit_set"],
            ev_cats=day["ev_cats"],
            industry_map=industry_map,
        )
    return out


def _event_disclosure() -> dict:
    """事件 known_at 口径披露（方案 b）。协议不合法即 fail-closed。"""
    from quantbox.research.event_semantics import disclosure_payload

    return disclosure_payload()


def _resolve_worker_count(requested: int) -> int:
    """0 -> 自动(cpu-1)；其余原样返回，下限 1。"""
    if requested == 0:
        import os

        return max(1, (os.cpu_count() or 2) - 1)
    return max(1, int(requested))
