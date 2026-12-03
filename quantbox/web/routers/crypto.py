"""Crypto / 永续只读面板端点。

从 quantbox/web/app.py 拆出（该文件曾 2258 行 / 48 路由）。这里**只搬迁**：路径、方法、
返回结构全不变（`tests/test_web_router_split.py` 对整张路由表做快照，并与拆分前逐字段比对）。

本域的处理函数都是很薄的委托层，真正的逻辑早已在 `quantbox/web/crypto_*.py` 里。

`_perp_status_cache` / `_PERP_STATUS_CACHE_TTL` 随迁（只被 `perp_demo_status_api` 使用），
但 app.py 会再导出它们——`tests/test_web_contracts.py` 直接改 `web._perp_status_cache`
来测 TTL 缓存，再导出保证拿到的是**同一个 dict 对象**，改动仍然可见。

鉴权不受影响：那是 app 级 HTTP 中间件（app.py:46），不是逐路由依赖。
"""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()

@router.get("/api/crypto-data-maturity")
def crypto_data_maturity_api():
    """BTC/ETH 公开执行数据成熟度；轻量只读，不联网、不重算全盘数据。"""
    from quantbox.web.crypto_maturity import crypto_maturity_summary

    return crypto_maturity_summary()

@router.get("/api/crypto-radar")
def crypto_radar_api():
    """最新不可变 Crypto 启动雷达；只读本地报告，不在 Web 请求内联网。"""
    from quantbox.web.crypto_radar import crypto_radar_status

    return crypto_radar_status()

@router.get("/api/crypto-radar-forward")
def crypto_radar_forward_api():
    """Crypto 雷达不可变前向 outcome 聚合；只读本地制品。"""
    from quantbox.web.crypto_radar_forward import crypto_radar_forward_status

    return crypto_radar_forward_status()

@router.get("/api/crypto-radar-forward-analysis")
def crypto_radar_forward_analysis_api():
    """冻结的 Crypto 雷达统计协议与就绪度；只读，不在请求内重算。"""
    from quantbox.web.crypto_radar_forward_analysis import (
        crypto_radar_forward_analysis_status,
    )

    return crypto_radar_forward_analysis_status()

@router.get("/api/crypto-radar-replay-research")
def crypto_radar_replay_research_api():
    """Crypto 雷达历史回放研究摘要；只读、描述性，不构成交易建议。"""
    from quantbox.web.crypto_radar_replay_research import (
        crypto_radar_replay_research_status,
    )

    return crypto_radar_replay_research_status()

@router.get("/api/crypto-market-structure")
def crypto_market_structure_api():
    """最新市场结构简报；只读本地制品，请求内不重算。"""
    from quantbox.web.crypto_market_structure import crypto_market_structure_status

    return crypto_market_structure_status()


@router.get("/api/paper-trading")
def paper_trading_api(capital_usdt: float = 10000.0):
    """M1 模拟盘（纸面记账）；只读账本与最近一次读数制品，请求内不联网、不触发读取。

    普通默认值而不是 `Query(...)`：路由在本项目里也被当普通函数直接调用（smoke 与测试），
    `Query` 默认值会让无参调用拿到 FieldInfo。本金的范围由 `paper_trading_status` 夹取。
    """
    from quantbox.web.paper_trading import paper_trading_status

    return paper_trading_status(capital_usdt=capital_usdt)


@router.get("/api/crypto-experiment-lab")
def crypto_experiment_lab_api():
    """受控 Crypto 实验室治理状态；只读，不运行实验或搜索参数。"""
    from quantbox.web.crypto_experiment_lab import crypto_experiment_lab_status

    return crypto_experiment_lab_status()

_perp_status_cache: dict = {"ts": 0.0, "data": None}

_PERP_STATUS_CACHE_TTL = 5.0

@router.get("/api/perp-demo-status")
def perp_demo_status_api():
    """OKX Demo 只读状态汇总（非真实资金，脱敏）。无凭证/断网给结构化错误，不误报空仓。"""
    import time as _time
    now = _time.time()
    if _perp_status_cache["data"] is not None and now - _perp_status_cache["ts"] < _PERP_STATUS_CACHE_TTL:
        return _perp_status_cache["data"]
    from quantbox.live.status import gather_perp_demo_status
    from quantbox.paths import ROOT
    cfg = ROOT / "okx_demo_config.json"
    status = gather_perp_demo_status(cfg, ["BTC/USDT"], 5.0)
    _perp_status_cache["ts"] = now
    _perp_status_cache["data"] = status
    return status
