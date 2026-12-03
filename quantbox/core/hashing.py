"""内容寻址哈希的唯一实现。

为什么需要这个模块：canonical-JSON + SHA256 这套助手函数此前被逐字复制到 16 个
模块里，一共 30 处定义（29 个模块级函数 + `ScreenBacktest._sha256_file`）。本仓库
每一份不可变制品——严格回放证据包、假设证据、同步 manifest、执行轨、A 股观察/
追踪台账、Crypto 雷达与回放——都把这些摘要绑进自己的自引用 SHA 并跨模块交叉校验。
只要任何一份副本发生漂移（多一个空格、`sort_keys` 忘了、`ensure_ascii` 改了），
交叉校验就会在不该失败的地方失败，或者更糟：在该失败的地方通过。

合并前已逐一验证等价（见 `tests/test_hashing.py`）：
  * 13 个 canonical-JSON 副本对 7 组代表性 payload 逐字节相同；
  * 5 个 `_sha256_file` 副本 + 1 个 `_sha256_stream` 对 空/1MB 边界/多 chunk
    文件与 `hashlib.sha256(blob)` 逐位相同。

因此本次合并**不改变任何既有摘要**，已落盘的证据包继续校验通过。

口径（冻结，不得随意修改——改动会使全部历史摘要失效）：
  * `ensure_ascii=False`：中文事件标签按 UTF-8 原样写入，不转成 \\uXXXX；
  * `sort_keys=True`：键序不影响摘要；
  * `separators=(",", ":")`：无多余空白；
  * `allow_nan=False`：NaN/Infinity 直接报错而不是写出非法 JSON——数据坏了要
    fail-closed，不能悄悄产出一个"看起来有效"的摘要。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import IO

__all__ = [
    "HASH_CHUNK_BYTES",
    "canonical_json",
    "sha256_bytes",
    "sha256_file",
    "sha256_payload",
    "sha256_stream",
]

# 逐块读取的块大小。合并前 5 个副本全部用 1MiB，保持不变。
HASH_CHUNK_BYTES = 1024 * 1024


def canonical_json(value: object) -> bytes:
    """把任意可 JSON 序列化的对象编成规范字节串。

    NaN/Infinity 会抛 ValueError（`allow_nan=False`），不可序列化对象抛 TypeError。
    调用方若需要领域专属异常，应捕获后自行包装，不要放宽这里的口径。
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """字节串的 SHA256 十六进制摘要。"""
    return hashlib.sha256(data).hexdigest()


def sha256_payload(payload: object) -> str:
    """规范 JSON 编码后再取 SHA256——内容寻址的标准入口。"""
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def sha256_file(path: Path | str) -> str:
    """文件全内容的 SHA256，逐块读取以支持大文件。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_stream(fileobj: IO[bytes]) -> str:
    """已打开的二进制流的 SHA256（从当前位置读到结尾）。

    不 seek：调用方自己决定起点，这样才能对 tar 成员等流式内容取摘要。
    """
    digest = hashlib.sha256()
    for chunk in iter(lambda: fileobj.read(HASH_CHUNK_BYTES), b""):
        digest.update(chunk)
    return digest.hexdigest()
