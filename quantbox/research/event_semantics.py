"""事件 known_at 口径披露的只读读取器。

用户于 2026-07-27 在两个选项中选了 (b)：不改 `known_at` 计算，而是把回测与生产之间
的信息差显式写下来。协议正文在
`quantbox/research/protocols/ashare_event_known_at_semantics_v1.json`。

本模块只做三件事：
  * 加载并 fail-closed 校验该协议（缺字段 / 不是 frozen / 声称改变了计算 → 拒绝）；
  * 产出一段可以直接塞进回测审计的 `event_known_at_disclosure`；
  * 用真实的 `hist_events.parquet` 复核协议里记录的 measured_facts 是否还成立，
    对不上就如实报 drift，而不是悄悄用新数字覆盖协议。

刻意不做的事：不修改任何冻结协议、不改事件权重、不联网、不写任何制品。
"""

from __future__ import annotations

import json
from pathlib import Path

from quantbox.core.hashing import canonical_json, sha256_bytes

PROTOCOL_PATH = (
    Path(__file__).parent / "protocols" / "ashare_event_known_at_semantics_v1.json"
)
PROTOCOL_ID = "ashare_event_known_at_semantics_v1"

# 协议必须存在的顶层字段；缺任何一个即 fail-closed。
REQUIRED_KEYS = (
    "protocol_id",
    "protocol_version",
    "nature",
    "status",
    "why",
    "decision_record",
    "measured_facts",
    "disclosed_differentials",
    "open_questions_must_close_before_formal_use",
    "semantics",
    "binding_requirement",
    "prohibitions",
)

# 这三个位必须为 false：本协议是披露，声称自己改变了计算就是自相矛盾。
FORBIDDEN_TRUE_SEMANTICS = (
    "changes_known_at_computation",
    "changes_event_weights",
    "changes_any_historical_number",
)

# 披露不是许可：四个资格位必须全 false。
REQUIRED_FALSE_ELIGIBILITY = (
    "eligible_for_parameter_selection",
    "eligible_for_validation",
    "eligible_for_holdout",
    "eligible_for_promotion",
)


class EventSemanticsError(RuntimeError):
    """协议缺失、结构不合法，或声称了它不该声称的东西。"""


def protocol_sha256() -> str:
    """规范化后的协议摘要（CRLF 克隆不会改变它）。"""
    return sha256_bytes(canonical_json(load_protocol()))


def load_protocol(path: Path | str = PROTOCOL_PATH) -> dict:
    p = Path(path)
    if not p.is_file():
        raise EventSemanticsError(f"披露协议缺失: {p}")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EventSemanticsError(f"披露协议不可解析: {exc}") from exc
    if not isinstance(doc, dict):
        raise EventSemanticsError("披露协议必须是 JSON 对象")

    missing = [k for k in REQUIRED_KEYS if k not in doc]
    if missing:
        raise EventSemanticsError(f"披露协议缺字段: {missing}")
    if doc.get("protocol_id") != PROTOCOL_ID:
        raise EventSemanticsError(
            f"protocol_id 不符: {doc.get('protocol_id')!r} != {PROTOCOL_ID!r}"
        )
    if doc.get("status") != "frozen":
        raise EventSemanticsError(f"披露协议必须 frozen，当前 status={doc.get('status')!r}")

    sem = doc.get("semantics")
    if not isinstance(sem, dict):
        raise EventSemanticsError("semantics 必须是对象")
    for key in FORBIDDEN_TRUE_SEMANTICS:
        if sem.get(key) is not False:
            raise EventSemanticsError(
                f"semantics.{key} 必须为 false —— 披露协议不得声称自己改变了计算"
            )
    for key in REQUIRED_FALSE_ELIGIBILITY:
        if sem.get(key) is not False:
            raise EventSemanticsError(
                f"semantics.{key} 必须为 false —— 披露不是晋级许可"
            )

    if not doc.get("disclosed_differentials"):
        raise EventSemanticsError("disclosed_differentials 不得为空（否则这份披露没有内容）")
    if not doc.get("open_questions_must_close_before_formal_use"):
        raise EventSemanticsError("open_questions 不得为空：未核实项必须显式列出")
    for q in doc["open_questions_must_close_before_formal_use"]:
        if q.get("status") != "unverified":
            raise EventSemanticsError(
                f"open_question {q.get('id')!r} 的 status 必须是 unverified；"
                "核实完成应改协议版本，而不是就地改状态"
            )
    return doc


def disclosure_payload() -> dict:
    """可直接塞进回测审计的披露段。

    只带摘要与索引，不把整份协议复制进每个审计（协议 SHA 已足够定位原文）。
    """
    doc = load_protocol()
    return {
        "disclosure_protocol_id": doc["protocol_id"],
        "disclosure_protocol_version": doc["protocol_version"],
        "disclosure_protocol_sha256": protocol_sha256(),
        "decision": doc["decision_record"]["chosen"],
        "decision_date": doc["decision_record"]["date"],
        "differential_ids": [d["id"] for d in doc["disclosed_differentials"]],
        # v2 起区分"仍存在的差异"与"已修复的差异"。后者仍需暴露: 它说明**更早的制品**
        # 是在不同语义下产生的, 消费者据此才能判断历史数字能否与今天的直接比较。
        "resolved_differential_ids": [
            d["id"] for d in doc.get("resolved_differentials", [])
        ],
        "open_question_ids": [
            q["id"] for q in doc["open_questions_must_close_before_formal_use"]
        ],
        "changes_any_historical_number": doc["semantics"]["changes_any_historical_number"],
        "eligible_for_promotion": doc["semantics"]["eligible_for_promotion"],
        "note": (
            "事件 known_at 采用『T 日收盘后即已知』口径。生产 observer 触发于 "
            "15:40-17:10，晚于该时点发布的盘后披露事件回测可用、当日生产不可用；"
            "入场在 T+1 开盘，故非前视，但覆盖优于当前生产配置。详见协议原文。"
        ),
    }


def verify_measured_facts(events_frame=None, data_root: Path | str | None = None) -> dict:
    """用真实事件表复核协议里记录的 measured_facts。

    只报告，不修改协议。对不上就如实标 drift —— 协议里的数字是某个时点的观测，
    表在增长，drift 本身不是错误；错误的是让协议数字与现实静默分叉。
    """
    import pandas as pd

    doc = load_protocol()
    facts = doc["measured_facts"]
    if events_frame is None:
        root = Path(data_root) if data_root is not None else Path("data")
        path = root / "events" / "hist_events.parquet"
        if not path.is_file():
            return {
                "status": "unavailable",
                "reason": f"事件表不存在: {path}",
                "recorded": {k: facts.get(k) for k in ("rows", "lineage_counts")},
            }
        events_frame = pd.read_parquet(path)

    observed_rows = int(len(events_frame))
    observed_lineage = (
        {str(k): int(v) for k, v in events_frame["lineage"].value_counts().items()}
        if "lineage" in events_frame.columns
        else {}
    )
    recorded_lineage = dict(facts.get("lineage_counts") or {})
    drift = {
        "rows": {"recorded": facts.get("rows"), "observed": observed_rows}
        if observed_rows != facts.get("rows")
        else None,
        "lineage_counts": {"recorded": recorded_lineage, "observed": observed_lineage}
        if observed_lineage != recorded_lineage
        else None,
        "new_lineage_classes": sorted(set(observed_lineage) - set(recorded_lineage)),
    }
    drift = {k: v for k, v in drift.items() if v}
    return {
        "status": "matches" if not drift else "drifted",
        "measured_at": facts.get("measured_at"),
        "observed_rows": observed_rows,
        "observed_lineage_counts": observed_lineage,
        "drift": drift,
        "note": (
            "drift 不等于错误：事件表会继续增长。它只说明协议里的观测数字需要在下一个"
            "协议版本里刷新，不要就地改冻结协议。"
        ),
    }
