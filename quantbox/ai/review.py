"""选股结果的AI复核: 把量化信号打包给LLM做"最后一道人工审查"。

定位: LLM不产生选股(那是量化因子的活), 只做人类分析师式的交叉核查——
公司背景/行业景气/信号质量/利好出尽风险, 这些机器分数看不出的东西。

两种模式:
1. 配置了 ai_config.json -> 调用任意OpenAI兼容API(DeepSeek/Kimi/GPT等), 结果存reports/
2. 没配置 -> 导出结构化提示词md文件, 手动粘贴到任意聊天AI

ai_config.json 格式(放工作目录, 已加入.gitignore, 也可在面板"AI复核"页配置):
{"base_url": "https://api.deepseek.com", "api_key": "sk-...", "model": "deepseek-chat"}
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from quantbox.paths import REPORTS_DIR, ROOT
from quantbox.config import get_config

CONFIG_PATH = str(ROOT / "ai_config.json")


# ---------------- 背景数据增强 ----------------


def _news_enrichment(symbols: list[str], per_stock: int = 3, max_stocks: int = 25) -> dict[str, list[str]]:
    """逐股近7日新闻标题(带日期), 给AI读材料。接口连续失败即放弃, 不拖慢复核。"""
    try:
        from quantbox.data.news import stock_news
    except ImportError:
        return {}
    out: dict[str, list[str]] = {}
    misses = 0
    for sym in symbols[:max_stocks]:
        if misses >= 2 and not out:
            break  # 前两只全失败视为接口不可用
        try:
            df = stock_news(sym, limit=10)
        except Exception:
            misses += 1
            continue
        if df is None or df.empty:
            misses += 1
            continue
        recent = df[df["dt"] >= pd.Timestamp.now() - pd.Timedelta(days=7)]
        titles = [
            f"{pd.Timestamp(r['dt']):%m-%d} {str(r['title'])[:50]}"
            for _, r in recent.head(per_stock).iterrows()
        ]
        if titles:
            out[sym] = titles
    return out


def _telegraph_digest(limit: int = 10) -> list[str]:
    """市场7x24快讯摘要, 给AI当大盘背景。"""
    try:
        from quantbox.data.news import market_telegraph

        df = market_telegraph(limit=limit)
        if df is None or df.empty:
            return []
        return [
            f"{pd.Timestamp(r['dt']):%m-%d %H:%M} {(str(r.get('title') or '') or str(r.get('content') or ''))[:60]}"
            for _, r in df.iterrows()
        ]
    except Exception:
        return []


def _comment_enrichment(symbols: list[str]) -> dict[str, dict]:
    """千股千评(东财, 单次全市场): 机构参与度/主力成本/综合得分, 给AI当背景。失败返回空。"""
    try:
        import akshare as ak

        from quantbox.data._util import call_with_timeout as _call

        raw = _call(ak.stock_comment_em, timeout=get_config().data_source.stock_comment_timeout_s)
        if raw is None or raw.empty:
            return {}
        raw = raw.rename(
            columns={
                "代码": "symbol",
                "机构参与度": "inst_part",
                "主力成本": "main_cost",
                "综合得分": "comment_score",
                "目前排名": "rank",
            }
        )
        raw["symbol"] = raw["symbol"].astype(str).str.zfill(6)
        sub = raw[raw["symbol"].isin(set(symbols))]
        out = {}
        for _, r in sub.iterrows():
            out[r["symbol"]] = {
                "inst_part": r.get("inst_part"),
                "main_cost": r.get("main_cost"),
                "comment_score": r.get("comment_score"),
            }
        return out
    except Exception:
        return {}


# ---------------- 提示词 ----------------


def build_prompt(
    screen: dict,
    enrich: dict[str, dict] | None = None,
    news: dict[str, list[str]] | None = None,
    telegraph: list[str] | None = None,
) -> str:
    """把选股JSON(榜单+事件雷达+千股千评+新闻+快讯)转成结构化复核提示词。"""
    enrich = enrich or {}
    lines = [
        "你是一位严谨的A股卖方分析师, 请对下面量化选股结果做独立复核。",
        "量化系统已完成技术面+事件面打分和操作分类, 你的任务不是重新选股, 而是补上机器看不到的维度:",
        "",
        "1. **公司背景**: 主营业务是什么? 在行业里什么地位? 当前行业景气度和政策环境如何?",
        "2. **信号质量**: 预增是不是低基数/一次性收益? 增持金额是否象征性? 回购是否'忽悠式'? 龙虎榜是机构真买还是对倒?",
        "3. **利好出尽**: 事件是否已被股价充分定价(结合250日位置和近期涨幅判断)?",
        "4. **操作分类复核**: 量化给出的操作建议(短线关注/中线跟踪/观望/回避)是否合理? 你会怎么调整?",
        "5. **矛盾信号**: 各信号间是否互相打架(如减持+回购并存)?",
        "",
        f"## 选股日期: {screen.get('date')}",
        "",
        "## 综合榜(技术+事件融合)",
        _picks_table(screen.get("picks") or [], enrich),
    ]
    tracks = screen.get("tracks") or {}
    for key in ("smart", "forecast"):
        tr = tracks.get(key)
        if tr and tr.get("rows"):
            lines.extend(["", f"## {tr['title']}", _track_table(tr["rows"])])

    radar = screen.get("radar") or {}
    sections = radar.get("sections") or []
    if sections:
        lines.extend(["", "## 全市场事件雷达(背景参考)"])
        for sec in sections:
            rows = sec.get("rows") or []
            if not rows:
                continue
            head = ", ".join(f"{r.get('symbol')}{r.get('name')}" for r in rows[:6])
            lines.append(f"- {sec['title']}: {head}")

    if news:
        lines.extend(["", "## 入选股近7日新闻标题(判断利好出尽/蹭热点用)"])
        for sym, titles in news.items():
            lines.append(f"- {sym}: " + " / ".join(titles))

    if telegraph:
        lines.extend(["", "## 市场7x24快讯摘要(大盘/政策背景)"])
        lines.extend(f"- {t}" for t in telegraph)

    lines.extend(
        [
            "",
            "## 输出要求(严格按此结构)",
            "### 第一部分: 逐股复核表",
            "对综合榜+聪明钱榜每只股票一行markdown表格:",
            "| 代码 | 名称 | 主营(一句话) | 评级(重点关注/一般/回避) | 操作建议(短线/中线/观望/回避+理由) | 主要风险 |",
            "### 第二部分: 组合诊断",
            "- 风格/行业集中度提醒(名单是否扎堆同一题材?)",
            "- 与量化操作分类不一致的股票及你的理由",
            "### 第三部分: 重点研究清单",
            "- 最值得深入研究的2-3只: 买入逻辑、建议观察周期、什么信号出现应放弃",
            "",
            "注意: 基于你的知识判断, 知识可能滞后, 不确定的地方明确标注'需核实', 不要编造数据。",
        ]
    )
    return "\n".join(lines)


def _picks_table(picks: list[dict], enrich: dict[str, dict]) -> str:
    if not picks:
        return "(空)"
    has_enrich = bool(enrich)
    header = "| 代码 | 名称 | 现价 | 总分 | 技术 | 事件 | 250日位置 | RS | 量化操作建议 | 入选理由 | 事件标签 | 最新消息 |"
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|"
    if has_enrich:
        header = header[:-1] + " 机构参与度 | 主力成本 |"
        sep = sep + "---|---|"
    lines = [header, sep]
    for p in picks:
        pos = f"{p['pos_250d']:.0%}" if p.get("pos_250d") is not None else "-"
        rs = f"{p['rs20']:+.0%}" if p.get("rs20") is not None else "-"
        act = p.get("action") or "-"
        note = p.get("action_note") or ""
        row = (
            f"| {p.get('symbol')} | {p.get('name')} | {p.get('close')} | {p.get('score')} "
            f"| {p.get('tech_score')} | {p.get('event_score')} | {pos} | {rs} "
            f"| {act}({note}) | {p.get('reasons') or ''} | {p.get('event_tags') or ''} | {p.get('latest_news') or ''} |"
        )
        if has_enrich:
            e = enrich.get(str(p.get("symbol")), {})
            row = row[:-1] + f" {e.get('inst_part', '-')} | {e.get('main_cost', '-')} |"
        lines.append(row)
    return "\n".join(lines)


def _track_table(rows: list[dict]) -> str:
    if not rows:
        return "(空)"
    keys = [k for k in rows[0].keys() if k != "action_note"]
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "") if r.get(k) is not None else "") for k in keys) + " |")
    return "\n".join(lines)


# ---------------- 配置与调用 ----------------


def load_config(path: str | None = None) -> dict | None:
    p = Path(path or CONFIG_PATH)
    if not p.exists():
        return None
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
        if cfg.get("api_key") and cfg.get("base_url"):
            return cfg
    except Exception:
        pass
    return None


def save_config(base_url: str, api_key: str, model: str, path: str | None = None) -> None:
    p = Path(path or CONFIG_PATH)
    p.write_text(
        json.dumps(
            {"base_url": base_url.strip(), "api_key": api_key.strip(), "model": model.strip() or "deepseek-chat"},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def call_llm(prompt: str, cfg: dict, timeout: float = 180) -> str:
    """OpenAI兼容 chat/completions 调用。"""
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
        json={
            "model": cfg.get("model", "deepseek-chat"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": cfg.get("temperature", 0.3),
            "max_tokens": cfg.get("max_tokens", 4000),
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def review(
    screen: dict,
    config_path: str | None = None,
    report_dir: str | Path | None = None,
) -> tuple[str, Path]:
    """执行AI复核。返回(模式, 输出文件路径)。模式: 'api' 或 'prompt'。"""
    if report_dir is None:
        report_dir = REPORTS_DIR
    report_dir = Path(report_dir)
    report_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")

    symbols = [str(p.get("symbol")) for p in (screen.get("picks") or [])]
    for tr in (screen.get("tracks") or {}).values():
        symbols.extend(str(r.get("symbol")) for r in (tr.get("rows") or []))
    symbols = list(dict.fromkeys(symbols))
    enrich = _comment_enrichment(symbols)
    news = _news_enrichment(symbols)
    telegraph = _telegraph_digest()
    prompt = build_prompt(screen, enrich, news=news, telegraph=telegraph)

    cfg = load_config(config_path)
    if cfg is None:
        out = report_dir / f"ai_prompt_{stamp}.md"
        out.write_text(prompt, encoding="utf-8")
        return "prompt", out

    answer = call_llm(prompt, cfg)
    out = report_dir / f"ai_review_{stamp}.md"
    header = (
        f"# AI复核报告 {screen.get('date')}\n\n"
        f"> 模型: {cfg.get('model')} @ {cfg.get('base_url')} | 生成于 {datetime.now():%Y-%m-%d %H:%M}\n"
        f"> AI观点仅供交叉验证, 不构成投资建议\n\n"
    )
    out.write_text(header + answer, encoding="utf-8")
    return "api", out
