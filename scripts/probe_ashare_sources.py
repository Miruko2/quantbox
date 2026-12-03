"""A股数据源连通性探测: 在当前网络(代理)下逐个测试候选接口。"""

import sys
import time

sys.path.insert(0, ".")

import akshare as ak  # noqa: E402

from quantbox.data.news import _call  # noqa: E402

CASES = [
    ("东财-日线", lambda: ak.stock_zh_a_hist(symbol="600519", period="daily", start_date="20250601", end_date="20260705", adjust="qfq"), 20),
    ("腾讯-日线", lambda: ak.stock_zh_a_hist_tx(symbol="sh600519", start_date="20250601", end_date="20260705", adjust="qfq"), 20),
    ("新浪-日线", lambda: ak.stock_zh_a_daily(symbol="sh600519", start_date="20250601", end_date="20260705", adjust="qfq"), 20),
    ("东财-全场快照", lambda: ak.stock_zh_a_spot_em(), 25),
    ("新浪-全场快照", lambda: ak.stock_zh_a_spot(), 60),
    ("东财-个股新闻", lambda: ak.stock_news_em(symbol="600519"), 20),
    ("财联社-快讯", lambda: ak.stock_info_global_cls(symbol="全部"), 20),
    ("东财-全球快讯", lambda: ak.stock_info_global_em(), 20),
    ("东财-龙虎榜", lambda: ak.stock_lhb_detail_em(start_date="20260626", end_date="20260703"), 25),
    ("东财-个股信息", lambda: ak.stock_individual_info_em(symbol="600519"), 20),
    ("雪球-个股快照", lambda: ak.stock_individual_spot_xq(symbol="SH600519"), 20),
]

print(f"{'接口':<14} {'结果':<6} 耗时/说明")
print("-" * 60)
usable = []
for name, fn, timeout in CASES:
    t0 = time.time()
    try:
        df = _call(fn, timeout=timeout)
        n = len(df) if df is not None else 0
        elapsed = time.time() - t0
        status = "OK" if n > 0 else "空"
        print(f"{name:<14} {status:<6} {elapsed:.1f}s, {n} 行")
        if n > 0:
            usable.append(name)
    except Exception as exc:
        msg = str(exc).replace("\n", " ")[:70]
        print(f"{name:<14} FAIL   {type(exc).__name__}: {msg}")

print("\n可用接口:", usable)
