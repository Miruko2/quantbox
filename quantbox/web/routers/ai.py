"""AI 复核（LLM）面板端点。

从 quantbox/web/app.py 拆出。这里**只搬迁**：路径、方法、选项、返回结构全不变。

`_AI_NAME_RE`（文件名白名单，挡路径穿越）与 `_ai_lock` 随迁——只被本域使用。
app.py 会再导出它们：`tests/test_web_contracts.py` 直接读 `web._AI_NAME_RE`
断言正则必须双端锚定。

`REPORT_DIR` **不搬**：它是全局共享路径，且被 `tests/test_dashboard_confidence.py`
monkeypatch。处理函数体内 `from quantbox.web.app import REPORT_DIR`——函数内的
from-import 每次调用重新读属性，所以 monkeypatch 依然生效，也不产生模块级循环导入。

注意本域有两个端点有副作用，不在运维冒烟里（见 `tests/test_web_contracts.py` 的说明）：
`ai_models` 会 `requests` 打 `{base_url}/models`；`ai_run` 会真跑 LLM 复核。
"""

from __future__ import annotations

import json
import re as _re
import threading as _threading
import time

from fastapi import APIRouter, HTTPException

router = APIRouter()

_ai_lock = _threading.Lock()

_AI_NAME_RE = _re.compile(r"^ai_(review|prompt)_[0-9_]+\.md$")

@router.get("/api/ai/config")
def ai_config_get():
    from quantbox.ai.review import load_config

    cfg = load_config()
    if not cfg:
        return {"configured": False, "base_url": "https://api.deepseek.com", "model": "deepseek-chat", "key_masked": ""}
    key = cfg.get("api_key", "")
    masked = (key[:4] + "****" + key[-4:]) if len(key) > 10 else "****"
    return {
        "configured": True,
        "base_url": cfg.get("base_url", ""),
        "model": cfg.get("model", ""),
        "key_masked": masked,
    }

@router.post("/api/ai/config")
def ai_config_post(payload: dict):
    from quantbox.ai.review import load_config, save_config

    base_url = str(payload.get("base_url") or "").strip()
    model = str(payload.get("model") or "").strip()
    api_key = str(payload.get("api_key") or "").strip()
    if not base_url:
        raise HTTPException(400, "base_url不能为空")
    if not api_key:
        # 留空表示沿用已保存的key
        old = load_config()
        if not old:
            raise HTTPException(400, "首次配置必须填api_key")
        api_key = old["api_key"]
    save_config(base_url, api_key, model)
    return {"ok": True}

@router.get("/api/ai/models")
def ai_models():
    """拉取OpenAI兼容接口的可用模型列表({base_url}/models)。"""
    from quantbox.ai.review import load_config

    cfg = load_config()
    if not cfg:
        raise HTTPException(400, "先保存API配置(base_url + api_key)")
    import requests as _rq

    url = cfg["base_url"].rstrip("/") + "/models"
    try:
        r = _rq.get(url, headers={"Authorization": f"Bearer {cfg['api_key']}"}, timeout=20)
        r.raise_for_status()
        data = r.json()
    except Exception as exc:  # noqa: BLE001 透传给前端
        raise HTTPException(502, f"拉取模型失败: {exc}")
    items = data.get("data") or data.get("models") or []
    ids = sorted(
        str(m.get("id") or m.get("name") or "")
        for m in items
        if (m.get("id") or m.get("name"))
    )
    return {"models": [i for i in ids if i]}

@router.get("/api/ai/reviews")
def ai_reviews():
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    files = []
    for f in sorted(REPORT_DIR.glob("ai_*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
        if _AI_NAME_RE.match(f.name):
            files.append(
                {
                    "name": f.name,
                    "kind": "review" if f.name.startswith("ai_review") else "prompt",
                    "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime)),
                }
            )
    return files

@router.get("/api/ai/review/{name}")
def ai_review_content(name: str):
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    if not _AI_NAME_RE.match(name):
        raise HTTPException(400, "非法文件名")
    p = REPORT_DIR / name
    if not p.exists():
        raise HTTPException(404, "文件不存在")
    return {"name": name, "content": p.read_text(encoding="utf-8")}

@router.post("/api/ai/run")
def ai_run(payload: dict | None = None):
    """对指定日期(默认最新)的选股报告执行AI复核。同步执行, LLM最长约3分钟。"""
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    from quantbox.ai.review import review

    date = str((payload or {}).get("date") or "").strip()
    if date:
        p = REPORT_DIR / f"screen_{date}.json"
        if not p.exists():
            raise HTTPException(404, f"无{date}的选股报告")
    else:
        files = sorted(REPORT_DIR.glob("screen_*.json"), reverse=True)
        if not files:
            raise HTTPException(404, "没有选股报告, 先运行 screen")
        p = files[0]

    if not _ai_lock.acquire(blocking=False):
        raise HTTPException(409, "已有复核任务在运行, 请稍候")
    try:
        screen_data = json.loads(p.read_text(encoding="utf-8"))
        mode, out = review(screen_data, report_dir=REPORT_DIR)
        return {"mode": mode, "name": out.name, "content": out.read_text(encoding="utf-8")}
    except Exception as exc:  # noqa: BLE001 把底层错误透传给前端展示
        raise HTTPException(500, f"复核失败: {exc}")
    finally:
        _ai_lock.release()
