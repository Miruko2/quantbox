"""内容寻址哈希唯一实现的契约测试。

背景：`canonical_json` / `sha256_*` 这套助手此前被逐字复制到 16 个模块共 30 处。
本仓库每一份不可变制品都把这些摘要绑进自引用 SHA 并跨模块交叉校验，任何一份副本
漂移都会让校验在不该失败的地方失败（或更糟：在该失败的地方通过）。合并成
`quantbox/core/hashing.py` 之后，本套负责两件事：

1. **口径冻结**：canonical JSON 的四个参数（ensure_ascii=False / sort_keys=True /
   separators=(",",":") / allow_nan=False）与 1MiB 分块大小写成断言。改动它们会
   使全部历史摘要失效，所以必须先让这些测试红掉，逼人显式面对。
2. **等价性**：所有模块里保留的私有别名必须与共享实现是同一个对象，
   证明"合并"是真的合并，而不是又多了一份副本。
"""

from __future__ import annotations

import hashlib
import json
import math

import pytest

from quantbox.core.hashing import (
    HASH_CHUNK_BYTES,
    canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_payload,
    sha256_stream,
)


# ==================== 1. 口径冻结 ====================


class TestCanonicalJsonContract:
    def test_keys_are_sorted(self):
        assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
        assert canonical_json({"b": 1, "a": 2}) == b'{"a":2,"b":1}'

    def test_no_whitespace(self):
        blob = canonical_json({"a": 1, "b": [1, 2], "c": {"d": 3}})
        assert b" " not in blob
        assert blob == b'{"a":1,"b":[1,2],"c":{"d":3}}'

    def test_unicode_is_not_escaped(self):
        """ensure_ascii=False：中文事件标签按 UTF-8 原样写入。

        若退化成 ensure_ascii=True，所有含中文的历史摘要会全部改变。
        """
        blob = canonical_json({"tag": "龙虎榜"})
        assert "龙虎榜".encode() in blob
        assert b"\\u" not in blob

    def test_nan_and_inf_fail_closed(self):
        """allow_nan=False：坏数据必须报错，不能写出非法 JSON 再算个"有效"摘要。"""
        for bad in (float("nan"), math.inf, -math.inf):
            with pytest.raises(ValueError):
                canonical_json({"x": bad})

    def test_unserialisable_raises_typeerror(self):
        with pytest.raises(TypeError):
            canonical_json({"x": object()})

    def test_returns_bytes_not_str(self):
        assert isinstance(canonical_json({}), bytes)

    def test_matches_explicit_json_dumps_spec(self):
        """把口径钉死成一份独立表达式，防止有人"顺手"改参数。"""
        payload = {"z": [3, 2, 1], "a": {"n": None, "t": True}, "u": "中文"}
        expected = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        assert canonical_json(payload) == expected

    def test_accepts_non_dict_roots(self):
        assert canonical_json([1, 2]) == b"[1,2]"
        assert canonical_json("s") == b'"s"'
        assert canonical_json(42) == b"42"


class TestSha256Helpers:
    def test_sha256_bytes_matches_hashlib(self):
        for blob in (b"", b"x", "中文".encode()):
            assert sha256_bytes(blob) == hashlib.sha256(blob).hexdigest()

    def test_sha256_payload_is_canonical_then_sha(self):
        payload = {"b": 1, "a": [1, {"k": "中文"}]}
        assert sha256_payload(payload) == hashlib.sha256(
            canonical_json(payload)
        ).hexdigest()

    def test_sha256_payload_ignores_key_order(self):
        assert sha256_payload({"a": 1, "b": 2}) == sha256_payload({"b": 2, "a": 1})

    def test_digest_is_64_hex_chars(self):
        d = sha256_payload({"a": 1})
        assert len(d) == 64
        assert set(d) <= set("0123456789abcdef")

    def test_chunk_size_is_frozen_at_1mib(self):
        assert HASH_CHUNK_BYTES == 1024 * 1024


class TestSha256File:
    @pytest.mark.parametrize(
        "size",
        [
            0,
            1,
            HASH_CHUNK_BYTES - 1,
            HASH_CHUNK_BYTES,          # 恰好一块
            HASH_CHUNK_BYTES + 1,      # 跨块边界
            HASH_CHUNK_BYTES * 2 + 7,  # 多块
        ],
    )
    def test_matches_hashlib_across_chunk_boundaries(self, tmp_path, size):
        blob = (bytes(range(256)) * (size // 256 + 1))[:size]
        p = tmp_path / "b.bin"
        p.write_bytes(blob)
        assert sha256_file(p) == hashlib.sha256(blob).hexdigest()

    def test_accepts_str_path(self, tmp_path):
        p = tmp_path / "b.bin"
        p.write_bytes(b"abc")
        assert sha256_file(str(p)) == sha256_file(p)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(OSError):
            sha256_file(tmp_path / "nope.bin")

    def test_stream_matches_file(self, tmp_path):
        blob = bytes(range(256)) * 5000
        p = tmp_path / "b.bin"
        p.write_bytes(blob)
        with p.open("rb") as fh:
            assert sha256_stream(fh) == hashlib.sha256(blob).hexdigest()

    def test_stream_does_not_seek(self, tmp_path):
        """不 seek：调用方决定起点，才能对 tar 成员等流式内容取摘要。"""
        blob = b"HEADER" + b"BODY" * 100
        p = tmp_path / "b.bin"
        p.write_bytes(blob)
        with p.open("rb") as fh:
            fh.read(6)
            assert sha256_stream(fh) == hashlib.sha256(b"BODY" * 100).hexdigest()


# ==================== 2. 等价性：别名必须是同一个对象 ====================

# (模块, 私有别名, 期望的共享实现)
ALIASES = [
    ("quantbox.research.strict_evidence", "_canonical_json", canonical_json),
    ("quantbox.research.strict_evidence", "_sha256_bytes", sha256_bytes),
    ("quantbox.research.strict_evidence", "_sha256_file", sha256_file),
    ("quantbox.data.sync_manifest", "_sha256_bytes", sha256_bytes),
    ("quantbox.market.crypto_radar", "_canonical_bytes", canonical_json),
    ("quantbox.market.crypto_radar", "_sha256_payload", sha256_payload),
    ("quantbox.market.crypto_radar_forward", "_canonical_bytes", canonical_json),
    ("quantbox.market.crypto_radar_forward", "_sha256_payload", sha256_payload),
    ("quantbox.market.crypto_radar_replay", "_canonical_bytes", canonical_json),
    ("quantbox.market.crypto_radar_replay", "_sha256_payload", sha256_payload),
    ("quantbox.market.crypto_radar_replay_ablation", "_canonical_bytes", canonical_json),
    ("quantbox.market.crypto_radar_replay_ablation", "_sha256_payload", sha256_payload),
    ("quantbox.market.crypto_radar_replay_analysis", "_canonical_bytes", canonical_json),
    ("quantbox.market.crypto_radar_replay_analysis", "_sha256_payload", sha256_payload),
    ("quantbox.market.crypto_radar_replay_consistency", "_canonical_bytes", canonical_json),
    ("quantbox.market.crypto_radar_replay_consistency", "_sha256_payload", sha256_payload),
    ("quantbox.market.crypto_radar_replay_horizon", "_canonical_bytes", canonical_json),
    ("quantbox.market.crypto_radar_replay_horizon", "_sha256_payload", sha256_payload),
    ("quantbox.market.crypto_radar_replay_v2_brief", "_canonical_bytes", canonical_json),
    ("quantbox.market.crypto_radar_replay_v2_brief", "_sha256_payload", sha256_payload),
    ("quantbox.production.ashare_observer", "_canonical_bytes", canonical_json),
    ("quantbox.production.ashare_observer", "_sha256", sha256_bytes),
    ("quantbox.production.ashare_tracking", "_canonical_bytes", canonical_json),
    ("quantbox.production.data_archive", "_sha256_file", sha256_file),
    ("quantbox.production.data_archive", "_sha256_stream", sha256_stream),
    ("quantbox.research.track_record", "_canonical_bytes", canonical_json),
    ("quantbox.research.long_horizon_reversal", "_sha256_file", sha256_file),
    ("quantbox.data.perpetual", "_sha256_file", sha256_file),
]


@pytest.mark.parametrize("modname,attr,shared", ALIASES)
def test_module_alias_is_the_shared_implementation(modname, attr, shared):
    """别名必须 `is` 共享实现——否则说明又多了一份副本。"""
    import importlib

    mod = importlib.import_module(modname)
    assert hasattr(mod, attr), f"{modname}.{attr} 消失了，调用点/测试导入会断"
    assert getattr(mod, attr) is shared, f"{modname}.{attr} 不是共享实现"


def test_no_module_redefines_a_hash_helper():
    """守卫：除 core/hashing.py 外，任何模块都不得再定义这些名字。

    这条是防复发的——下一个人复制粘贴一份 `_canonical_bytes` 时会红。
    """
    import ast
    from pathlib import Path

    banned = {
        "_canonical_bytes",
        "_canonical_json",
        "_sha256_payload",
        "_sha256_bytes",
        "_sha256_stream",
    }
    root = Path(__file__).resolve().parents[1] / "quantbox"
    offenders = []
    for path in root.rglob("*.py"):
        if "__pycache__" in path.parts or path.name == "hashing.py":
            continue
        tree = ast.parse(path.read_text("utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in banned:
                # sync_manifest._canonical_json 保留领域异常包装，是有意的例外
                if path.name == "sync_manifest.py" and node.name == "_canonical_json":
                    continue
                offenders.append(f"{path.relative_to(root)}:{node.lineno} {node.name}")
    assert not offenders, "重新出现了本地哈希实现:\n" + "\n".join(offenders)


def test_sync_manifest_canonical_json_wraps_errors_in_domain_exception():
    """有意的例外：manifest 路径按 SyncManifestError 捕获，必须保持。"""
    from quantbox.data.sync_manifest import SyncManifestError, _canonical_json

    assert _canonical_json({"b": 1, "a": 2}) == canonical_json({"b": 1, "a": 2})
    with pytest.raises(SyncManifestError):
        _canonical_json({"x": float("nan")})


def test_sync_manifest_file_sha256_delegates(tmp_path):
    from quantbox.data.sync_manifest import file_sha256

    p = tmp_path / "b.bin"
    p.write_bytes(b"quantbox")
    assert file_sha256(p) == sha256_file(p) == hashlib.sha256(b"quantbox").hexdigest()


def test_screen_backtest_sha256_file_delegates(tmp_path):
    from quantbox.research.screen_backtest import ScreenBacktest

    p = tmp_path / "b.bin"
    p.write_bytes(b"quantbox")
    assert ScreenBacktest._sha256_file(p) == sha256_file(p)
