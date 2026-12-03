"""crypto 三层币宇宙的**声明式**清单（2026-08-20，外部交叉审查裁定项 ①）。

为什么需要它：此前每个消费方各自反推宇宙——简报从"现存哪些文件"反推，unit 里
硬编码 35 币，研究白名单是另一个常量。后果是**目录整体消失时宇宙自己缩小**，
监控看不出来（审查方称之为"假绿"，实测成立）。声明在先，才有"该有却没了"。

三层，边界刻意不同：

- `RESEARCH_ADMITTED`（29）：**不在这里声明**，从 `candidate_spec_v2` 引用。
  它是数据审计定下的准入闭集，动它要改冻结口径，不能有第二份定义。
- `COLLECT_CCYS`（35）：滑窗采集与日更续采的宇宙，故意宽于研究白名单——
  今天不采一个币是不可逆的，采了但永不准入只花 ~2 次请求/天（单向不对称）。
  **unit 文件里的清单必须与这里逐字符一致**，由 `tests/test_deploy_linux_units.py`
  钉住；unit 仍保留硬编码，因为改采集池要以 unit/bundle 变更的形式被 root 审。
- 展示层：**不声明白名单**。盘上多出来的币（雷达扫描残留等）按 `unexpected`
  如实列出、照常展示，但不参与"输入是否对齐"的判定——否则本机 11 个从来没有
  OI 的展示币会让页面永久变黄，真落后反而看不见。

`universe_fingerprint()` 进制品：宇宙一变，制品里就看得见，不用比对代码。
"""

from __future__ import annotations

import hashlib
import json

from quantbox.research.candidate_spec_v2 import AUDIT_PASSED_SYMBOLS

UNIVERSE_SCHEMA_VERSION = "1.0.0"

# 研究准入闭集（29）：唯一定义在 candidate_spec_v2，这里只是别名。
RESEARCH_ADMITTED: frozenset[str] = AUDIT_PASSED_SYMBOLS

# 采集/续采宇宙（35）。与 quantbox-oi-collect / quantbox-rubik-stats-collect /
# quantbox-perp-refresh 三个 unit 的清单同源，有测试断言一致。
COLLECT_CCYS: tuple[str, ...] = (
    "AAVE", "ADA", "ARB", "ATOM", "AVAX", "BCH", "BNB", "BTC", "CRV", "DOGE",
    "DOT", "DYDX", "ETC", "ETH", "FIL", "GALA", "HMSTR", "HYPE", "KAITO",
    "LINK", "LTC", "MASK", "NEAR", "PARTI", "PEOPLE", "PEPE", "SHIB", "SOL",
    "SUI", "TRX", "UNI", "VIRTUAL", "WLD", "XLM", "XRP",
)

# 采集但未准入研究的 6 个币（流动性下限挡住，等逐币滑点模型；见
# candidate_spec_v2.AUDIT_PASSED_SYMBOLS 注释）。派生量，便于自检不用手抄。
COLLECTED_NOT_ADMITTED: tuple[str, ...] = tuple(
    sorted(set(COLLECT_CCYS) - set(RESEARCH_ADMITTED))
)


def universe_layers() -> dict:
    """三层宇宙的只读快照（进制品用；确定性、可哈希）。"""
    return {
        "schema_version": UNIVERSE_SCHEMA_VERSION,
        "research_admitted": sorted(RESEARCH_ADMITTED),
        "collect": list(COLLECT_CCYS),
        "collected_not_admitted": list(COLLECTED_NOT_ADMITTED),
    }


def universe_fingerprint() -> str:
    """三层清单的 sha256。宇宙变更在制品里可见，不必对比代码。"""
    payload = json.dumps(universe_layers(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "COLLECTED_NOT_ADMITTED",
    "COLLECT_CCYS",
    "RESEARCH_ADMITTED",
    "UNIVERSE_SCHEMA_VERSION",
    "universe_fingerprint",
    "universe_layers",
]
