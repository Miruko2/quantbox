"""通用假设注册表与族层面控制（并行验证多个预注册假设）。

日历时间是这个项目的硬约束：A 股要等两个完整月，Crypto 要等 30 天 + 30 个成熟 T+24。
串行验证意味着"等半年得到一个答案"。唯一不违反纪律的加速方式是**同一段等待期里并行前向
验证多个预注册假设**，代价是必须做族层面的多重比较控制——否则"试得多自然有一个显著"。

本模块提供三件事：
1. **注册即提交 JSON**：`protocols/hypotheses/<id>.json` 是预注册行为本身，
   `registered_at` 必须早于该假设的 `forward_start`（事后补注册一律 fail-closed）；
2. **族**：`protocols/hypothesis_family_v1.json` 声明族 alpha、成员与校正方法；
   成员数进入 Holm 校正，加成员会自动收紧所有成员的门槛；
3. **只读族状态**：把每个成员的当前状态汇总，能算 p 值时给出校正后判定。

它不产生信号、不跑回测、不晋级；判定仍由各自协议的判定器（如 A3-adjudicator、
crypto forward analysis）给出。
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from pathlib import Path

from quantbox.paths import REPORTS_DIR
from quantbox.research.multiple_testing import holm_decisions
from quantbox.research.strict_evidence import (
    _canonical_json,
    _sha256_bytes,
    _sha256_file,
    get_code_commit,
)

PROTOCOL_DIR = Path(__file__).parent / "protocols"
HYPOTHESIS_DIR = PROTOCOL_DIR / "hypotheses"
FAMILY_PATH = PROTOCOL_DIR / "hypothesis_family_v1.json"
EVIDENCE_SUBDIR = ("automation", "hypothesis_evidence")

REQUIRED_FIELDS = (
    "hypothesis_id", "schema_version", "status", "market", "registered_at",
    "forward_start", "population", "endpoint", "horizon", "decision_protocol",
    "semantics",
)
VALID_MARKETS = frozenset({"ashare", "crypto", "crossasset"})
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class HypothesisError(RuntimeError):
    """假设描述符不可信（缺字段/未冻结/事后补注册等），一律 fail-closed。"""


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HypothesisError(f"unreadable descriptor {path.name}: {exc}") from exc


def validate_hypothesis(spec: dict, *, source: str = "<memory>") -> dict:
    """校验单个假设描述符；返回原对象以便链式使用。"""
    missing = [field for field in REQUIRED_FIELDS if field not in spec]
    if missing:
        raise HypothesisError(f"{source}: missing fields {missing}")
    if spec.get("schema_version") != 1:
        raise HypothesisError(f"{source}: unsupported schema_version")
    if spec.get("status") != "frozen":
        raise HypothesisError(
            f"{source}: status={spec.get('status')!r}; only frozen descriptors may be used"
        )
    if spec.get("market") not in VALID_MARKETS:
        raise HypothesisError(f"{source}: unknown market {spec.get('market')!r}")
    for field in ("registered_at", "forward_start"):
        if not _ISO_DATE.match(str(spec.get(field))):
            raise HypothesisError(f"{source}: {field} must be ISO YYYY-MM-DD")
    window_start = spec.get("window_start")
    if window_start is not None and not _ISO_DATE.match(str(window_start)):
        raise HypothesisError(f"{source}: window_start must be ISO YYYY-MM-DD")
    if window_start is not None and str(window_start) < str(spec["forward_start"]):
        # 数据窗口早于预注册边界是允许的，但必须显式披露，不能默默当成前向样本。
        if not spec.get("pre_registration_disclosure"):
            raise HypothesisError(
                f"{source}: window_start {window_start} precedes forward_start "
                f"{spec['forward_start']}; pre_registration_disclosure is required"
            )
    if str(spec["registered_at"]) > str(spec["forward_start"]):
        raise HypothesisError(
            f"{source}: registered_at {spec['registered_at']} is after forward_start "
            f"{spec['forward_start']}; retro-registration is not pre-registration"
        )
    semantics = spec.get("semantics") or {}
    for flag in ("automatic_parameter_search", "champion_promotion", "order_entry"):
        if semantics.get(flag) is not False:
            raise HypothesisError(
                f"{source}: semantics.{flag} must be false in a research hypothesis"
            )
    return spec


def list_hypotheses(directory: Path | str = HYPOTHESIS_DIR) -> list[dict]:
    """加载并校验全部注册假设（按 id 排序）；重复 id fail-closed。"""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    out: dict[str, dict] = {}
    for path in sorted(directory.glob("*.json")):
        spec = validate_hypothesis(_load_json(path), source=path.name)
        hid = str(spec["hypothesis_id"])
        if hid in out:
            raise HypothesisError(f"duplicate hypothesis_id {hid} in {path.name}")
        if path.stem != hid:
            raise HypothesisError(
                f"{path.name}: filename must equal hypothesis_id ({hid})"
            )
        spec["descriptor_sha256"] = _sha256_bytes(_canonical_json(
            {k: v for k, v in spec.items() if k != "descriptor_sha256"}
        ))
        spec["descriptor_file_sha256"] = _sha256_file(path)
        out[hid] = spec
    return [out[hid] for hid in sorted(out)]


def load_hypothesis(
    hypothesis_id: str, directory: Path | str = HYPOTHESIS_DIR,
) -> dict:
    for spec in list_hypotheses(directory):
        if spec["hypothesis_id"] == hypothesis_id:
            return spec
    raise HypothesisError(f"unknown hypothesis_id {hypothesis_id!r}")


def load_family(path: Path | str = FAMILY_PATH) -> dict:
    family = _load_json(Path(path))
    for field in ("family_id", "schema_version", "status", "family_alpha",
                  "multiple_testing_correction", "members"):
        if field not in family:
            raise HypothesisError(f"family descriptor missing {field}")
    if family["status"] != "frozen":
        raise HypothesisError("family descriptor must be frozen")
    if family["multiple_testing_correction"] != "holm_bonferroni":
        raise HypothesisError("family correction is frozen to holm_bonferroni")
    alpha = float(family["family_alpha"])
    if not 0.0 < alpha <= 0.2:
        raise HypothesisError(f"family_alpha out of range: {alpha}")
    if not isinstance(family["members"], list) or not family["members"]:
        raise HypothesisError("family must declare at least one member")
    return family


def family_status(
    *,
    p_values: dict[str, float] | None = None,
    hypothesis_dir: Path | str = HYPOTHESIS_DIR,
    family_path: Path | str = FAMILY_PATH,
    today: date | None = None,
) -> dict:
    """只读族状态：成员、注册时间、族 alpha 与（有 p 值时）校正后判定。

    成员数量参与 Holm 校正：**再加一个假设会自动收紧所有成员的门槛**，这正是
    并行验证必须付出的代价，写在代码里而不是靠人记得。
    """
    family = load_family(family_path)
    specs = {s["hypothesis_id"]: s for s in list_hypotheses(hypothesis_dir)}
    today = today or datetime.now(timezone.utc).date()

    members: list[dict] = []
    unregistered: list[str] = []
    for member_id in family["members"]:
        spec = specs.get(member_id)
        if spec is None:
            unregistered.append(member_id)
            members.append({
                "hypothesis_id": member_id,
                "registered": False,
                "status": "descriptor_missing",
            })
            continue
        members.append({
            "hypothesis_id": member_id,
            "registered": True,
            "market": spec["market"],
            "registered_at": spec["registered_at"],
            "forward_start": spec["forward_start"],
            "forward_days_elapsed": max(
                0, (today - date.fromisoformat(spec["forward_start"])).days
            ),
            "decision_protocol": spec["decision_protocol"],
            "horizon": spec["horizon"],
            "descriptor_sha256": spec["descriptor_sha256"],
        })

    out = {
        "family_id": family["family_id"],
        "family_alpha": float(family["family_alpha"]),
        "multiple_testing_correction": family["multiple_testing_correction"],
        "member_count": len(family["members"]),
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "members": members,
        "descriptors_missing": unregistered,
        "code_commit": get_code_commit(),
        # 族状态只报告；晋级/交易许可与本模块无关。
        "eligible_for_promotion": False,
        "requires_user_authorization_before_trading": True,
    }
    if unregistered:
        out["status"] = "incomplete_registry"
        out["reason"] = (
            "family declares members without a frozen descriptor: "
            + ", ".join(unregistered)
        )
        return out

    if not p_values:
        out["status"] = "collecting"
        out["reason"] = (
            "no member has produced a p-value yet; family correction is not "
            "applicable until at least one formal test exists"
        )
        return out

    unknown = sorted(set(p_values) - set(family["members"]))
    if unknown:
        raise HypothesisError(
            f"p-values supplied for non-members {unknown}; a hypothesis must be "
            "registered in the family before its result can be corrected"
        )
    # 缺 p 值的成员按 1.0 计入族规模：不允许"只把显著的那几个拿来校正"。
    padded = {mid: float(p_values.get(mid, 1.0)) for mid in family["members"]}
    out["status"] = "corrected"
    out["decisions"] = holm_decisions(padded, out["family_alpha"])
    out["reason"] = (
        "Holm-Bonferroni applied across all declared members; members without a "
        "p-value are counted as 1.0 so the family size cannot be shrunk after "
        "seeing results"
    )
    return out


def hypothesis_evidence_dir(
    hypothesis_id: str, report_root: Path | str = REPORTS_DIR,
) -> Path:
    return Path(report_root).joinpath(*EVIDENCE_SUBDIR) / hypothesis_id


def write_hypothesis_evidence(
    hypothesis_id: str,
    payload: dict,
    *,
    report_root: Path | str = REPORTS_DIR,
    hypothesis_dir: Path | str = HYPOTHESIS_DIR,
) -> Path:
    """为任意注册假设写不可变证据（复用严格回放那套绑定与幂等规则）。

    绑定 descriptor SHA + code commit + 自引用 SHA；同 run_id 内容不同 fail-closed。
    未注册的假设不允许写证据——先预注册，再产出结果。
    """
    spec = load_hypothesis(hypothesis_id, hypothesis_dir)
    run_id = payload.get("run_id")
    if not run_id:
        raise HypothesisError("evidence payload missing run_id")
    code_commit = get_code_commit()
    if not code_commit or code_commit == "unknown":
        raise HypothesisError("evidence requires a resolvable git code_commit")

    body = dict(payload)
    body.update({
        "schema_version": 1,
        "kind": "hypothesis_evidence",
        "hypothesis_id": hypothesis_id,
        "descriptor_sha256": spec["descriptor_sha256"],
        "code_commit": code_commit,
        "eligible_for_parameter_selection": False,
        "eligible_for_promotion": False,
        "requires_user_authorization_before_trading": True,
    })
    body["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    body["evidence_logical_sha256"] = _sha256_bytes(_canonical_json(
        {k: v for k, v in body.items() if k != "created_at"}
    ))

    target_dir = hypothesis_evidence_dir(hypothesis_id, report_root) / str(run_id)
    target = target_dir / "evidence.json"
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise HypothesisError(f"existing evidence at {target} is corrupt") from exc
        if existing.get("evidence_logical_sha256") != body["evidence_logical_sha256"]:
            raise HypothesisError(
                f"evidence run_id={run_id} already exists with different content; "
                "fail-closed to prevent overwriting a recorded result"
            )
        return target
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name("evidence.json.tmp")
    tmp.write_text(
        json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(target)
    return target
