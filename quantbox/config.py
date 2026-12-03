"""配置集中化: 把散落各模块的常量收敛到一处, 支持根目录 quantbox_config.json 覆盖。

设计原则(E2 任务铁律: 只收敛, 不做花哨的分层配置系统):
- 这里的值是"默认值", 各模块仍用 dataclass 自带默认值, 但默认值从 config 取
- 用户在仓库根放 quantbox_config.json 可浅合并覆盖任意字段(顶层键对应下面的组名)
- 不做环境变量/命令行/多层继承, 保持"能一行 import 拿到值"的简单性

覆盖示例(quantbox_config.json, 放仓库根):
  {"screen": {"candidate_pool": 100, "top_n": 10},
   "data_source": {"default_timeout_s": 20},
   "futures": {"funding_per_day": 0.0004}}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any

from quantbox.paths import ROOT


def _load_overrides() -> dict[str, Any]:
    """读 ROOT/quantbox_config.json; 不存在或解析失败返回空 dict(静默降级, 不阻塞)。"""
    cfg_path = ROOT / "quantbox_config.json"
    if not cfg_path.exists():
        return {}
    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 配置文件解析失败不影响业务, 用默认值
        return {}


@dataclass
class ScreenGroup:
    """A股选股默认参数(原 ScreenConfig 散落值 + 事件/消息开关)。"""
    # 风险过滤
    min_price: float = 3.0
    min_float_cap: float = 3e9
    max_float_cap: float = 8e10
    min_amount: float = 1e8
    exclude_boards: tuple = ("北交所",)
    max_pct_60d: float = 60.0
    # 因子筛选
    top_n: int = 20
    candidate_pool: int = 300
    history_days: int = 250
    # 事件与消息面
    with_events: bool = True
    with_news: bool = True
    event_weight: float = 6.0
    # 聪明钱赛道
    smart_pool: int = 120
    smart_fetch_budget: int = 60


@dataclass
class DataSourceGroup:
    """数据源外呼超时(秒)与并发度。原散落: _util.DEFAULT_TIMEOUT_S + 各处 timeout=N。"""
    default_timeout_s: float = 15.0
    # 日线降级链每级超时(ashare.fetch_daily)
    daily_chain_timeout_s: float = 12.0
    # 全市场快照(东财/新浪各一档)
    spot_em_timeout_s: float = 15.0
    spot_sina_timeout_s: float = 90.0
    # 指数日线
    index_daily_timeout_s: float = 15.0
    # 个股新闻
    stock_news_timeout_s: float = 12.0
    # 事件源(events.py 各 _call 超时)
    event_holder_timeout_s: float = 20.0
    event_buyback_timeout_s: float = 20.0
    event_forecast_timeout_s: float = 25.0
    event_research_timeout_s: float = 30.0
    event_block_timeout_s: float = 20.0
    event_release_timeout_s: float = 20.0
    event_lhb_timeout_s: float = 20.0
    event_fund_flow_timeout_s: float = 40.0
    event_hot_timeout_s: float = 20.0
    event_zt_timeout_s: float = 15.0
    # event_study 历史采集(比线上更宽, 单次任务)
    es_history_forecast_timeout_s: float = 30.0
    es_history_research_timeout_s: float = 120.0
    es_history_holder_timeout_s: float = 60.0
    es_history_release_timeout_s: float = 60.0
    es_history_block_timeout_s: float = 45.0
    es_history_lhb_timeout_s: float = 30.0
    es_history_buyback_timeout_s: float = 45.0
    # 千股千评(ai/review)
    stock_comment_timeout_s: float = 30.0
    # 面板按需拉日线(A1)
    web_kline_fetch_timeout_s: float = 20.0
    # 行业映射(industry.py)
    industry_name_timeout_s: float = 20.0
    industry_cons_timeout_s: float = 15.0
    # 并发
    max_workers: int = 8
    same_source_semaphore: int = 8


@dataclass
class EventWindowGroup:
    """事件回看/前看窗口天数(原散落: events.py days=30, screen_backtest 常量)。"""
    lookback_event_days: int = 30  # 线上事件源默认窗口(增减持/回购/调研等)
    lookfwd_release_days: int = 45  # 解禁前看天数(未来解禁占流通比)


@dataclass
class FuturesGroup:
    """期货默认参数(原 core/futures.py 的 DEFAULT_* 模块常量)。"""
    maint_rate: float = 0.005
    funding_per_day: float = 0.0003


@dataclass
class BacktestGroup:
    """回测/ML/榜单追踪共用默认值。"""
    months: int = 12
    rebalance_days: int = 5
    backtest_top_n: int = 10
    ml_top_n: int = 10
    ml_train_min_months: int = 6
    ml_embargo_days: int = 5
    track_top_n: int = 10
    track_fetch_budget: int = 30
    track_eval_days: tuple = (5, 20)
    event_study_max_per_signal: int = 300
    event_study_fetch_budget: int = 400
    event_study_time_budget_min: float = 25.0
    weight_cap: float = 5.0


@dataclass
class Config:
    """全局配置根。字段名 = quantbox_config.json 的顶层键。"""
    screen: ScreenGroup = field(default_factory=ScreenGroup)
    data_source: DataSourceGroup = field(default_factory=DataSourceGroup)
    event_window: EventWindowGroup = field(default_factory=EventWindowGroup)
    futures: FuturesGroup = field(default_factory=FuturesGroup)
    backtest: BacktestGroup = field(default_factory=BacktestGroup)


def _merge(group_obj: Any, overrides: dict[str, Any]) -> Any:
    """把 overrides dict 浅合并进 group dataclass(只覆盖已知字段, 忽略多余键)。"""
    if not isinstance(overrides, dict):
        return group_obj
    valid = {f.name for f in fields(group_obj)}
    for k, v in overrides.items():
        if k in valid:
            try:
                setattr(group_obj, k, v)
            except Exception:  # noqa: BLE001 frozen/类型不匹配时跳过, 保默认值
                pass
    return group_obj


_CONFIG: Config | None = None


def get_config() -> Config:
    """单例配置(首次调用读 quantbox_config.json 并合并覆盖)。"""
    global _CONFIG
    if _CONFIG is not None:
        return _CONFIG
    cfg = Config()
    overrides = _load_overrides()
    cfg.screen = _merge(cfg.screen, overrides.get("screen"))
    cfg.data_source = _merge(cfg.data_source, overrides.get("data_source"))
    cfg.event_window = _merge(cfg.event_window, overrides.get("event_window"))
    cfg.futures = _merge(cfg.futures, overrides.get("futures"))
    cfg.backtest = _merge(cfg.backtest, overrides.get("backtest"))
    _CONFIG = cfg
    return _CONFIG


def reload_config() -> Config:
    """强制重读(测试用: 改了 quantbox_config.json 后重新合并)。"""
    global _CONFIG
    _CONFIG = None
    return get_config()
