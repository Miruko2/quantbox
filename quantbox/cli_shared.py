"""CLI 各域模块共用的最小公共层。

存在的唯一理由：`cli.py` 正在按域拆分（`cli_qeval` / `cli_data_ops` /
`cli_perp_data` …），而拆出去的模块**不允许 `import quantbox.cli`**，否则形成循环导入。
凡是被多个域共用的 helper 就沉到这里，而不是在各模块里复制一份——复制会让"同一个
`--symbols` 写法在不同命令下行为不同"这种 bug 有机可乘。

刻意保持极薄：这里只放参数解析，不放业务逻辑、不建 Typer 应用、不建 Console。
"""

from __future__ import annotations

import json

from quantbox.data.universe import expand_symbols
from quantbox.paths import DATA_DIR, REPORTS_DIR

DATA_ROOT = DATA_DIR
REPORT_ROOT = REPORTS_DIR


def _parse_symbols(symbols: str, market: str = "crypto") -> list[str]:
    """支持 'majors'/'top8' 关键字(crypto) 或逗号分隔列表"""
    return expand_symbols(symbols, market)


def _parse_params(params: str | None) -> dict:
    return json.loads(params) if params else {}
