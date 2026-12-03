"""探索性历史回测发现的只读披露与可采信性裁定。

## 为什么需要这个模块

会话中修掉指数窗口缺陷后跑出的历史回测显示：被冻结为主配置的 `smart_regime` 在两个窗口
都跑输基准 38–41 个百分点，而 `event` 单因子是唯一正收益。

这份结果**不可**用来退役 `smart_regime`——`strategy_retirement_v1` 的
`two_way_negative_direction` 要求生产前向 outcome，而实测 `production_outcome_direction`
为 `null`、独立信号日只有 1 个（门槛 5，目标 20）。但把它放着不写下来更危险：
下一个人翻到它，要么误当结论用，要么当噪声忽略。

所以本模块做三件事，一件也不多：

1. **fail-closed 读取**冻结协议 `ashare_exploratory_findings_v1`；
2. **核验被引用制品**的 SHA256 与其中的 measured_facts——数字必须能从制品复算，
   不接受"会话记忆转抄"；
3. 把裁定与预注册的确认性预测**原样**呈现给 `quantbox.cli exploratory-findings`。

它不跑回测、不改配置、不晋级、不下单。发现漂移时**只报告**，绝不回写协议——
协议一旦冻结，唯一合法的修改是新开一个 protocol_id。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from quantbox.paths import REPORTS_DIR

PROTOCOL_PATH = (
    Path(__file__).parent / "protocols" / "ashare_exploratory_findings_v1.json"
)

REQUIRED_TOP_LEVEL = (
    "protocol_id",
    "nature",
    "status",
    "binding",
    "evidence_artifacts",
    "measured_facts",
    "findings",
    "admissibility",
    "pre_registered_confirmatory_prediction",
    "semantics",
    "reporting",
)


class ExploratoryFindingsError(RuntimeError):
    """协议不可信（缺字段 / 未冻结 / 被引用制品对不上）——一律 fail-closed。"""


def protocol_sha256() -> str:
    return hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()


def load_protocol() -> dict[str, Any]:
    """读取并校验冻结协议。任何缺字段/未冻结都直接抛错，不返回半可信结构。"""
    if not PROTOCOL_PATH.is_file():
        raise ExploratoryFindingsError(f"协议缺失: {PROTOCOL_PATH}")
    try:
        payload = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ExploratoryFindingsError(f"协议不是合法 JSON: {exc}") from exc

    missing = [k for k in REQUIRED_TOP_LEVEL if k not in payload]
    if missing:
        raise ExploratoryFindingsError(f"协议缺少必需字段: {missing}")
    if payload.get("status") != "frozen":
        raise ExploratoryFindingsError(
            f"协议未冻结 (status={payload.get('status')!r})，拒绝使用"
        )
    if payload.get("protocol_id") != "ashare_exploratory_findings_v1":
        raise ExploratoryFindingsError(
            f"protocol_id 不符: {payload.get('protocol_id')!r}"
        )
    return payload


def _artifact_path(rel: str) -> Path:
    """协议里写的是 `reports/xxx.json`；解析到实际 REPORTS_DIR 下。"""
    name = rel.split("/")[-1]
    return REPORTS_DIR / name


def verify_artifacts(protocol: dict | None = None) -> list[dict[str, Any]]:
    """逐份核验被引用制品是否存在、SHA256 是否一致。

    只报告，不修复、不重算、不改协议。制品缺失时明确报 `missing`，
    绝不因为"读不到"就跳过或推断方向。
    """
    proto = protocol or load_protocol()
    out: list[dict[str, Any]] = []
    for art in proto["evidence_artifacts"]:
        p = _artifact_path(art["path"])
        row: dict[str, Any] = {"label": art.get("label"), "path": art["path"]}
        if not p.is_file():
            row.update(status="missing", detail=f"文件不存在: {p}")
            out.append(row)
            continue
        raw = p.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        row["sha256_expected"] = art.get("sha256")
        row["sha256_actual"] = actual
        row["bytes_expected"] = art.get("bytes")
        row["bytes_actual"] = len(raw)
        row["status"] = "match" if actual == art.get("sha256") else "sha_mismatch"
        out.append(row)
    return out


def verify_measured_facts(protocol: dict | None = None) -> dict[str, Any]:
    """把协议记录的数字与制品里的实际值逐项比对。

    存在的意义：协议里的数字必须**可从制品复算**。如果只是抄自某次会话输出，
    那它就是一段无法证伪的叙述——本项目的失败模式恰恰是静默错数据。
    """
    proto = protocol or load_protocol()
    facts = proto["measured_facts"]
    drift: list[str] = []
    checked = 0

    for art in proto["evidence_artifacts"]:
        label = art.get("label")
        p = _artifact_path(art["path"])
        if not p.is_file():
            drift.append(f"{label}: 制品缺失，无法复核")
            continue
        data = json.loads(p.read_text(encoding="utf-8"))

        # 窗口 / 规模
        for key, proto_val in (
            ("window", art.get("window")),
            ("signal_days", art.get("signal_days")),
            ("universe_size", art.get("universe_size")),
        ):
            checked += 1
            actual = data.get(key)
            if proto_val is not None and actual != proto_val:
                drift.append(f"{label}.{key}: 协议 {proto_val!r} vs 制品 {actual!r}")

        checked += 1
        bench = round(float(data.get("benchmark_return", 0.0)), 4)
        if art.get("benchmark_return") is not None and bench != art["benchmark_return"]:
            drift.append(
                f"{label}.benchmark_return: 协议 {art['benchmark_return']} vs 制品 {bench}"
            )

        cfgs = data.get("configs", {})
        ic = data.get("analytics", {}).get("ic", {})

        # 用默认参数把 cfgs/ic 绑进闭包：它们是外层循环变量，虽然这里同迭代内立即消费，
        # 但显式绑定比留一个 ruff B023 忽略更清楚（也避免将来把 extract 挪出循环时踩雷）。
        for metric, extract in (
            ("total_return", lambda c, _d=cfgs: _d.get(c, {}).get("total_return")),
            ("sharpe", lambda c, _d=cfgs: _d.get(c, {}).get("sharpe")),
            ("rank_ic_mean", lambda c, _d=ic: _d.get(c, {}).get("ic_mean")),
            ("rank_ic_n", lambda c, _d=ic: _d.get(c, {}).get("n")),
        ):
            recorded = facts.get(metric, {}).get(label, {})
            for cfg, want in recorded.items():
                checked += 1
                got = extract(cfg)
                if isinstance(want, float) and isinstance(got, (int, float)):
                    ok = abs(float(got) - want) < 5e-5
                else:
                    ok = got == want
                if not ok:
                    drift.append(
                        f"{label}.{metric}.{cfg}: 协议 {want!r} vs 制品 {got!r}"
                    )

    return {
        "checked": checked,
        "drift": drift,
        "verdict": "matches" if not drift else "drift_detected",
    }


def findings_payload(verify: bool = True) -> dict[str, Any]:
    """给 CLI / 报告用的完整只读载荷。"""
    proto = load_protocol()
    payload: dict[str, Any] = {
        "protocol_id": proto["protocol_id"],
        "protocol_sha256": protocol_sha256(),
        "status": proto["status"],
        "nature": proto["nature"],
        "does_not_modify": proto["binding"]["does_not_modify"],
        "findings": proto["findings"],
        "admissibility": proto["admissibility"],
        "prediction": proto["pre_registered_confirmatory_prediction"],
        "open_questions": proto.get("open_questions", []),
        "semantics": proto["semantics"],
    }
    if verify:
        payload["artifact_verification"] = verify_artifacts(proto)
        payload["measured_facts_verification"] = verify_measured_facts(proto)
    return payload
