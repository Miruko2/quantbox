"""背景壁纸：服务器端按天取图并缓存到磁盘（GET /api/wallpaper）。

- 缓存键是北京日期（固定 UTC+8，不依赖 tzdata）、kind（pc/mp）、slot（0–3）；文件放在
  `LOG_DIR/wallpaper_cache/<YYYYMMDD>/<kind>-<slot>.<webp|jpg|png>`，只留当天和前一天。
- 取图有界：固定来源与主机白名单，手动跟随最多 3 次跳转（只允许 https、443、无用户信息），
  单次尝试 15 s、同一键合计 30 s，类型和魔数都必须是 webp/jpeg/png，大小 10 KiB–3 MiB，
  超过 3 MiB 立即断开。不缩放、不查像素。
- 全部失败返回 204（no-store，`X-QB-Wallpaper: unavailable`），该键负缓存 10 分钟不再联网。
- 200 带 `private, max-age=N`（到北京时间次日 0 点，夹到 300–86400）；写缓存失败时图片照常
  返回，但改为 `no-store`。不发 ETag 和 Last-Modified。
- 联网并写盘，所以不进运维冒烟（tests/test_web_contracts.py 的 forbidden 列表）。
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from fastapi import HTTPException
from fastapi.responses import Response

log = logging.getLogger(__name__)

KINDS = ("pc", "mp")
SLOTS = 4
SOURCES = ("https://t.alcy.cc/{kind}", "https://t.mwm.moe/{kind}", "https://t.alcy.cc/{kind}")
ALLOWED_HOSTS = frozenset({"t.alcy.cc", "t.mwm.moe"})
ALLOWED_TYPES = ("image/webp", "image/jpeg", "image/png")
MAX_REDIRECTS = 3
ATTEMPT_BUDGET_S = 15.0
TOTAL_BUDGET_S = 30.0
LOCK_WAIT_S = 35.0
NEG_CACHE_S = 600.0
MIN_BYTES = 10 * 1024
MAX_BYTES = 3 * 1024 * 1024
KEEP_DAYS = 2
CONNECT_TIMEOUT_S = 4.0
READ_TIMEOUT_S = 8.0
CHUNK_BYTES = 64 * 1024
MIN_MAX_AGE_S = 300
MAX_MAX_AGE_S = 86400
USER_AGENT = "quantbox-dashboard/1 (+wallpaper)"
ACCEPT = "image/webp,image/jpeg,image/png"
BJT = timezone(timedelta(hours=8))

# 测试替换这两个名字（经路由的测试 monkeypatch；直接调用的测试传参）
_SESSION_FACTORY = requests.Session
_MONOTONIC = time.monotonic

_EXT = {"image/webp": "webp", "image/jpeg": "jpg", "image/png": "png"}
_DAY_DIR_RE = re.compile(r"^\d{8}$")

_KEY_LOCKS: dict[tuple[str, str, int], threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_NEG_CACHE: dict[tuple[str, str, int], float] = {}  # 键 -> 失效时刻（_MONOTONIC）


class _Reject(Exception):
    """本次尝试不合格，换下一个来源。"""


def cache_dir(log_dir: Path | str) -> Path:
    return Path(log_dir) / "wallpaper_cache"


def sniff_type(data: bytes) -> str | None:
    """按魔数判断图片类型；不是 webp/jpeg/png 时返回 None。"""
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    return None


def max_age_seconds(now: datetime) -> int:
    """距北京时间次日 0 点的秒数，夹到 300–86400。"""
    local = now.astimezone(BJT)
    midnight = (local + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    secs = int((midnight - local).total_seconds())
    return max(MIN_MAX_AGE_S, min(MAX_MAX_AGE_S, secs))


def _image_response(data: bytes, mime: str, max_age: int | None) -> Response:
    cache = f"private, max-age={max_age}" if max_age is not None else "no-store"
    return Response(content=data, media_type=mime, headers={
        "Cache-Control": cache, "X-Content-Type-Options": "nosniff",
    })


def _unavailable() -> Response:
    return Response(status_code=204, headers={
        "Cache-Control": "no-store", "X-QB-Wallpaper": "unavailable",
    })


def _valid_image(data: bytes) -> str | None:
    if not (MIN_BYTES <= len(data) <= MAX_BYTES):
        return None
    return sniff_type(data)


def _read_cache(day_dir: Path, kind: str, slot: int) -> tuple[bytes, str] | None:
    for ext in ("webp", "jpg", "png"):
        path = day_dir / f"{kind}-{slot}.{ext}"
        try:
            data = path.read_bytes()
        except OSError:
            continue
        mime = _valid_image(data)
        if mime is not None and _EXT[mime] == ext:
            return data, mime
        log.warning("壁纸缓存文件损坏，已删除: %s", path)
        try:
            path.unlink()
        except OSError:
            pass
    return None


def _write_cache(day_dir: Path, kind: str, slot: int, data: bytes, mime: str) -> None:
    day_dir.mkdir(parents=True, exist_ok=True)
    final = day_dir / f"{kind}-{slot}.{_EXT[mime]}"
    tmp = day_dir / f".{kind}-{slot}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, final)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _prune(cache_root: Path, now: datetime) -> None:
    """只留当天和前一天（北京日期）的目录。"""
    local = now.astimezone(BJT)
    keep = {(local - timedelta(days=i)).strftime("%Y%m%d") for i in range(KEEP_DAYS)}
    try:
        entries = list(cache_root.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.is_dir() and _DAY_DIR_RE.match(entry.name) and entry.name not in keep:
            shutil.rmtree(entry, ignore_errors=True)


def _check_url(url: str) -> None:
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError as exc:
        raise _Reject(f"端口非法: {url}") from exc
    if parts.scheme != "https":
        raise _Reject(f"不是 https: {url}")
    if parts.hostname not in ALLOWED_HOSTS:
        raise _Reject(f"主机不在白名单: {parts.hostname}")
    if port not in (None, 443):
        raise _Reject(f"端口不是 443: {port}")
    if parts.username is not None or parts.password is not None:
        raise _Reject("URL 带用户信息")


def _get(session, url: str, deadline: float):
    remaining = deadline - _MONOTONIC()
    if remaining <= 0:
        raise _Reject("超时")
    return session.get(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": ACCEPT},
        allow_redirects=False,
        stream=True,
        timeout=(min(CONNECT_TIMEOUT_S, remaining), min(READ_TIMEOUT_S, remaining)),
    )


def _attempt(session, url: str, deadline: float) -> tuple[bytes, str]:
    cur = url
    _check_url(cur)
    for hop in range(MAX_REDIRECTS + 1):
        resp = _get(session, cur, deadline)
        try:
            status = resp.status_code
            if status in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location")
                if not location:
                    raise _Reject(f"HTTP {status} 缺少 Location")
                if hop >= MAX_REDIRECTS:
                    raise _Reject(f"跳转超过 {MAX_REDIRECTS} 次")
                nxt = urljoin(cur, location)
                _check_url(nxt)
                cur = nxt
                continue
            if status != 200:
                raise _Reject(f"HTTP {status}")
            ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype not in ALLOWED_TYPES:
                raise _Reject(f"Content-Type 不符: {ctype or '无'}")
            declared = resp.headers.get("Content-Length")
            if declared is not None:
                try:
                    if int(declared) > MAX_BYTES:
                        raise _Reject(f"Content-Length 超限: {declared}")
                except ValueError:
                    pass
            buf = bytearray()
            for chunk in resp.iter_content(chunk_size=CHUNK_BYTES):
                if _MONOTONIC() > deadline:
                    raise _Reject("读取超时")
                if not chunk:
                    continue
                buf += chunk
                if len(buf) > MAX_BYTES:
                    raise _Reject("正文超过 3 MiB")
            if len(buf) < MIN_BYTES:
                raise _Reject(f"正文过小: {len(buf)} B")
            mime = sniff_type(bytes(buf))
            if mime is None:
                raise _Reject("魔数不是 webp/jpeg/png")
            return bytes(buf), mime
        finally:
            resp.close()
    raise _Reject(f"跳转超过 {MAX_REDIRECTS} 次")


def _fetch(kind: str, factory) -> tuple[tuple[bytes, str] | None, list[str]]:
    reasons: list[str] = []
    total_deadline = _MONOTONIC() + TOTAL_BUDGET_S
    session = factory()
    try:
        for template in SOURCES:
            url = template.format(kind=kind)
            now_m = _MONOTONIC()
            if now_m >= total_deadline:
                reasons.append("合计超过 30 s")
                break
            deadline = min(now_m + ATTEMPT_BUDGET_S, total_deadline)
            try:
                return _attempt(session, url, deadline), reasons
            except _Reject as exc:
                reasons.append(f"{url}: {exc}")
            except (requests.RequestException, OSError) as exc:
                reasons.append(f"{url}: {type(exc).__name__}: {exc}")
    finally:
        try:
            session.close()
        except Exception:  # noqa: BLE001 关闭失败不影响结果
            pass
    return None, reasons


def _key_lock(key: tuple[str, str, int]) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            # 顺带丢掉别的日期、当前没人持有的锁，字典不随天数增长
            for old in [k for k, v in _KEY_LOCKS.items() if k[0] != key[0] and not v.locked()]:
                del _KEY_LOCKS[old]
            lock = _KEY_LOCKS[key] = threading.Lock()
        return lock


def _negative(key: tuple[str, str, int]) -> bool:
    until = _NEG_CACHE.get(key)
    return until is not None and _MONOTONIC() < until


def _remember_failure(key: tuple[str, str, int]) -> None:
    now_m = _MONOTONIC()
    for old in [k for k, until in _NEG_CACHE.items() if until <= now_m]:
        _NEG_CACHE.pop(old, None)
    _NEG_CACHE[key] = now_m + NEG_CACHE_S


def wallpaper_response(
    kind: str,
    slot: int,
    *,
    cache_root: Path | str,
    now: datetime | None = None,
    session_factory=None,
) -> Response:
    if kind not in KINDS:
        raise HTTPException(400, detail="kind 必须是 pc 或 mp")
    if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < SLOTS:
        raise HTTPException(400, detail=f"slot 必须是 0–{SLOTS - 1} 的整数")
    current = now if now is not None else datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    root = Path(cache_root)
    day = current.astimezone(BJT).strftime("%Y%m%d")
    day_dir = root / day
    key = (day, kind, slot)
    max_age = max_age_seconds(current)

    hit = _read_cache(day_dir, kind, slot)
    if hit is not None:
        return _image_response(hit[0], hit[1], max_age)
    if _negative(key):
        return _unavailable()

    lock = _key_lock(key)
    if not lock.acquire(timeout=LOCK_WAIT_S):
        return _unavailable()  # 等锁超时不进负缓存
    try:
        hit = _read_cache(day_dir, kind, slot)
        if hit is not None:
            return _image_response(hit[0], hit[1], max_age)
        if _negative(key):
            return _unavailable()
        got, reasons = _fetch(kind, session_factory or _SESSION_FACTORY)
        if got is None:
            _remember_failure(key)
            log.warning("壁纸取图全部失败（%s-%s，%s），%d 分钟内不再尝试: %s",
                        kind, slot, day, int(NEG_CACHE_S // 60), "; ".join(reasons))
            return _unavailable()
        data, mime = got
        try:
            _write_cache(day_dir, kind, slot, data, mime)
        except OSError as exc:
            log.warning("壁纸缓存写盘失败（%s-%s，%s），本次照常返回但不让客户端缓存: %s",
                        kind, slot, day, exc)
            return _image_response(data, mime, None)
        _prune(root, current)
        return _image_response(data, mime, max_age)
    finally:
        lock.release()


__all__ = [
    "ALLOWED_HOSTS",
    "BJT",
    "SOURCES",
    "cache_dir",
    "max_age_seconds",
    "sniff_type",
    "wallpaper_response",
]
