"""事件类数据源连通性探测: 在当前网络(代理)下逐个测试领先指标接口。

这些接口都是"领先信号"数据源: 增减持/回购/业绩预告/机构调研/大宗交易/解禁/
主力资金/龙虎榜机构席位/涨停池/千股千评/指数(算相对强度用)。
"""

import sys
import time
from datetime import datetime, timedelta

sys.path.insert(0, ".")

import akshare as ak  # noqa: E402

from quantbox.data._util import call_with_timeout as _call  # noqa: E402

now = datetime.now()
d = lambda days: (now - timedelta(days=days)).strftime("%Y%m%d")  # noqa: E731

# 最近的季度末(业绩预告口径)
q = now.replace(day=1) - timedelta(days=1)
while q.month not in (3, 6, 9, 12):
    q = q.replace(day=1) - timedelta(days=1)
quarter_end = q.strftime("%Y%m%d")

CASES = [
    ("东财-股东增减持", lambda: ak.stock_ggcg_em(symbol="股东增持"), 25),
    ("东财-回购", lambda: ak.stock_repurchase_em(), 25),
    ("东财-业绩预告", lambda: ak.stock_yjyg_em(date=quarter_end), 25),
    ("东财-机构调研统计", lambda: ak.stock_jgdy_tj_em(date=d(30)), 30),
    ("东财-大宗交易统计", lambda: ak.stock_dzjy_mrtj(start_date=d(7), end_date=d(0)), 25),
    ("东财-解禁汇总", lambda: ak.stock_restricted_release_summary_em(symbol="全部股票", start_date=d(0), end_date=d(-30)), 25),
    ("东财-主力资金排行", lambda: ak.stock_individual_fund_flow_rank(indicator="5日"), 25),
    ("东财-龙虎榜机构统计", lambda: ak.stock_lhb_jgmmtj_em(start_date=d(7), end_date=d(0)), 25),
    ("东财-涨停池", lambda: ak.stock_zt_pool_em(date=d(3)), 25),
    ("东财-人气榜", lambda: ak.stock_hot_rank_em(), 25),
    ("东财-千股千评", lambda: ak.stock_comment_em(), 30),
    ("巨潮-股东增减持", lambda: ak.stock_hold_change_cninfo(symbol="全部"), 25),
    ("东财-指数日线", lambda: ak.index_zh_a_hist(symbol="000300", period="daily", start_date=d(400), end_date=d(0)), 20),
    ("新浪-指数日线", lambda: ak.stock_zh_index_daily(symbol="sh000300"), 20),
]

print(f"业绩预告期: {quarter_end}")
print(f"{'接口':<16} {'结果':<6} 耗时/说明")
print("-" * 72)
usable = []
for name, fn, timeout in CASES:
    t0 = time.time()
    try:
        df = _call(fn, timeout=timeout)
        n = len(df) if df is not None else 0
        elapsed = time.time() - t0
        status = "OK" if n > 0 else "空"
        cols = list(df.columns)[:8] if n else []
        print(f"{name:<16} {status:<6} {elapsed:.1f}s, {n}行 {cols}")
        if n > 0:
            usable.append(name)
    except Exception as exc:
        msg = str(exc).replace("\n", " ")[:60]
        print(f"{name:<16} FAIL   {type(exc).__name__}: {msg}")

print("\n可用接口:", usable)
