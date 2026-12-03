"""界面辅助路由：背景壁纸。

模块级只导入 fastapi；共享名字（LOG_DIR）在函数体内 `from quantbox.web.app import`，
这样 monkeypatch app 模块上的名字仍然生效，也不形成循环导入。
"""

from fastapi import APIRouter

router = APIRouter()


@router.get("/api/wallpaper")
def wallpaper_api(kind: str = "", slot: int = 0):
    """当天的背景壁纸（按北京日期、kind、slot 缓存在 logs/wallpaper_cache/）。

    缓存未命中时会联网取图并写盘，所以**不进运维冒烟**（tests/test_web_contracts.py 的
    forbidden 列表）。普通默认值而不是 `Query(...)`，与其它路由同一约定。
    """
    from quantbox.web.app import LOG_DIR
    from quantbox.web.wallpaper import cache_dir, wallpaper_response

    return wallpaper_response(kind, slot, cache_root=cache_dir(LOG_DIR))
