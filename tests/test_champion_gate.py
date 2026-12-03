"""冠军输出闸门测试(点1): 无有效冠军时, 日常榜单不得当成经验证的推荐。

registry.has_valid_champion(kind) 是闸门判据: champion.json 有非空且带 id 的记录才算有效。
旧失效模型文件仍在磁盘、champion.json 为空时, 必须判为无冠军(→ 榜单降级为研究观察)。
"""

from __future__ import annotations

from quantbox.research import registry


def test_no_champion_when_empty(monkeypatch):
    monkeypatch.setattr(registry, "load_champions", lambda: {})
    assert registry.has_valid_champion("screener") is False
    assert registry.has_valid_champion("ml") is False


def test_no_champion_when_record_has_no_id(monkeypatch):
    # champion.json 里有键但记录为空/无 id(如占位) → 仍判无效
    monkeypatch.setattr(registry, "load_champions", lambda: {"screener": {}, "ml": {"metrics": {}}})
    assert registry.has_valid_champion("screener") is False
    assert registry.has_valid_champion("ml") is False


def test_valid_champion_requires_id(monkeypatch):
    monkeypatch.setattr(
        registry, "load_champions",
        lambda: {"ml": {"id": "exp_20260709_010630_a7073697", "primary": 0.05}},
    )
    assert registry.has_valid_champion("ml") is True
    assert registry.has_valid_champion("screener") is False  # 未登记的 kind 无冠军
