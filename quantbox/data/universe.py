"""标的池定义"""

# OKX 现货 USDT 交易对(按流动性排序的主流币, 用现货价格研究合约策略是常见近似)
CRYPTO_MAJORS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "XRP/USDT",
    "DOGE/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "LINK/USDT",
    "LTC/USDT",
    "DOT/USDT",
    "UNI/USDT",
    "TRX/USDT",
    "NEAR/USDT",
    "APT/USDT",
    "OP/USDT",
    "ARB/USDT",
    "SUI/USDT",
    "BCH/USDT",
    "ATOM/USDT",
]

# 前8个流动性最好的, 优化时默认用这个子集控制耗时
CRYPTO_TOP8 = CRYPTO_MAJORS[:8]


def expand_symbols(symbols: str, market: str) -> list[str]:
    """CLI符号展开: 'majors'/'top8' 关键字 或 逗号分隔列表"""
    s = symbols.strip().lower()
    if market == "crypto":
        if s == "majors":
            return list(CRYPTO_MAJORS)
        if s == "top8":
            return list(CRYPTO_TOP8)
    return [x.strip() for x in symbols.split(",") if x.strip()]
