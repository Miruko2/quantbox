"""多重检验校正（单一实现，供 crypto secondary 与假设族共用）。

之前 Holm-Bonferroni 只存在于 `crypto_radar_forward_analysis._holm_adjust`。并行验证多个
假设之后，族层面的校正会被反复用到；同一套统计不能有两份实现，否则"哪份是真的"这个问题
会在最需要可信数字的时候出现。
"""

from __future__ import annotations


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni 阶梯校正（保持单调不减）。

    输入 {名称: 原始 p}；返回 {名称: 校正后 p}。排序对并列项按名称稳定化，
    保证同一输入永远得到同一输出。
    """
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for rank, (name, raw) in enumerate(ordered):
        value = min(1.0, float(raw) * (total - rank))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def holm_decisions(
    p_values: dict[str, float],
    family_alpha: float,
) -> dict[str, dict]:
    """按族 alpha 给出每个成员的校正后判定（只报告，不代表晋级）。"""
    adjusted = holm_adjust(p_values)
    return {
        name: {
            "raw_p_value": float(p_values[name]),
            "holm_adjusted_p_value": adjusted[name],
            "family_alpha": float(family_alpha),
            "reject_null_after_correction": adjusted[name] <= float(family_alpha),
        }
        for name in p_values
    }
