"""实验注册表 —— 每次评估落盘, 可追溯、可复现、防多重检验偏差。

目录布局(reports/experiments/):
  exp_{YYYYMMDD_HHMMSS}_{hash8}.json   每次 evaluate 的完整记录
  champion.json                        各 kind 的当前冠军(screener/ml/crypto)
  backlog.json                         待验证想法队列
  holdout_lock.json                    神圣 holdout 锁(锁区 + 家族/config 消费记录)
  hypothesis_families.json            预登记的假设家族及其配置变体

铁律实现:
- holdout 家族锁: 同一 hypothesis_family_id 只允许消费一次 holdout；改阈值/TopK
  产生新 config_hash 也不能重看同一锁区。旧 config_hash 锁继续保留兼容。
- 多重检验计数: 按假设家族去重；旧实验没有 family 时退回 config_hash。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from quantbox.paths import REPORTS_DIR

EXPERIMENTS_DIR = REPORTS_DIR / "experiments"
CHAMPION_PATH = EXPERIMENTS_DIR / "champion.json"
BACKLOG_PATH = EXPERIMENTS_DIR / "backlog.json"
HOLDOUT_LOCK_PATH = EXPERIMENTS_DIR / "holdout_lock.json"
HYPOTHESIS_FAMILIES_PATH = EXPERIMENTS_DIR / "hypothesis_families.json"


def _ensure_dir() -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)


def config_hash(config: dict) -> str:
    """配置指纹(8 位), 用于去重/复现/holdout 锁。对 dict 做稳定序列化。"""
    blob = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:8]


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data) -> None:
    _ensure_dir()
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# ---------------- 实验记录 ----------------

def save_experiment(exp: dict) -> Path:
    _ensure_dir()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    h = exp.get("config_hash") or config_hash(exp.get("config", {}))
    exp.setdefault("id", f"exp_{ts}_{h}")
    exp.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
    path = EXPERIMENTS_DIR / f"{exp['id']}.json"
    _write_json(path, exp)
    return path


def load_experiment(exp_id: str) -> dict | None:
    path = EXPERIMENTS_DIR / f"{exp_id}.json"
    return _read_json(path, None)


def list_experiments(last: int | None = None, kind: str | None = None) -> list[dict]:
    _ensure_dir()
    files = sorted(EXPERIMENTS_DIR.glob("exp_*.json"))
    out = []
    for f in files:
        d = _read_json(f, None)
        if d is None:
            continue
        if kind is not None and d.get("config", {}).get("kind") != kind:
            continue
        out.append(d)
    out.sort(key=lambda d: d.get("created_at", ""))
    if last is not None:
        out = out[-last:]
    return out


def n_trials(kind: str | None = None) -> int:
    """(保留)该 kind 已跑过的实验记录总数(含 baseline/reject/重复)。"""
    return len(list_experiments(kind=kind))


def validate_hypothesis_family_id(family_id: str) -> str:
    """校验并归一假设家族 ID；稳定 ASCII slug 便于锁文件/CLI 审计。"""
    value = str(family_id or "").strip().lower()
    if not (3 <= len(value) <= 80):
        raise ValueError("hypothesis_family_id 长度必须为 3..80")
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789._-")
    if value[0] not in allowed or any(ch not in allowed for ch in value):
        raise ValueError("hypothesis_family_id 只能含小写字母、数字、点、下划线、连字符")
    return value


def load_hypothesis_families() -> dict:
    return _read_json(HYPOTHESIS_FAMILIES_PATH, {})


def register_hypothesis_family(family_id: str, kind: str, config_hash_str: str,
                               hypothesis: str = "") -> dict:
    """在 validation 运行前登记家族；同配置不能事后改名到另一个家族。

    同一家族可在**未看 holdout 前**登记多个 train/validation 参数变体；一旦家族消费
    holdout，整个家族关闭，后续变体必须使用真正正交的新假设家族与新数据纪律。
    """
    family_id = validate_hypothesis_family_id(family_id)
    hypothesis = str(hypothesis or "").strip()
    if not hypothesis:
        raise ValueError("预登记假设不能为空；必须在 validation 前写清可证伪主张")
    families = load_hypothesis_families()
    for other_id, other in families.items():
        if other_id != family_id and config_hash_str in (other.get("config_hashes") or []):
            raise ValueError(f"config_hash={config_hash_str} 已登记到家族 {other_id}，不可事后改家族")

    existing = families.get(family_id)
    if existing is not None:
        if existing.get("kind") != kind:
            raise ValueError(f"家族 {family_id} 已属于 kind={existing.get('kind')}，不能改为 {kind}")
        original_hypothesis = str(existing.get("hypothesis") or "").strip()
        if original_hypothesis and original_hypothesis != hypothesis:
            raise ValueError(f"家族 {family_id} 的预登记假设不可在看结果后改写")
        if family_holdout_consumed_count(family_id) > 0:
            raise ValueError(f"家族 {family_id} 已消费 holdout，整个假设家族已关闭")
    else:
        existing = {
            "id": family_id,
            "kind": kind,
            "hypothesis": hypothesis,
            "registered_at": datetime.now().isoformat(timespec="seconds"),
            "config_hashes": [],
        }
    hashes = existing.setdefault("config_hashes", [])
    if config_hash_str not in hashes:
        hashes.append(config_hash_str)
    existing["last_registered_at"] = datetime.now().isoformat(timespec="seconds")
    families[family_id] = existing
    _write_json(HYPOTHESIS_FAMILIES_PATH, families)
    return existing


def distinct_trials(kind: str | None = None, extra_hash: str | None = None,
                    extra_family_id: str | None = None) -> int:
    """多重检验计数: 新实验按 hypothesis_family_id，旧实验退回 config_hash。

    - 排除 verdict=="baseline" 的实验(记录参照点, 不是一次检验)。
    - 同一家族的参数变体只算一个研究假设；家族内配置哈希仍全部留在预登记表审计。
    - 旧实验没有 family 时按 config_hash 去重，保持历史计数可解释。
    - extra_family_id 优先；仅旧调用方没有 family 时才使用 extra_hash。
    """
    trials: set[str] = set()
    for e in list_experiments(kind=kind):
        if e.get("verdict") == "baseline":
            continue
        family_id = e.get("hypothesis_family_id")
        if family_id:
            trials.add(f"family:{family_id}")
        else:
            h = e.get("config_hash")
            if h:
                trials.add(f"legacy-config:{h}")
    if extra_family_id:
        trials.add(f"family:{validate_hypothesis_family_id(extra_family_id)}")
    elif extra_hash:
        trials.add(f"legacy-config:{extra_hash}")
    return max(len(trials), 1)


# ---------------- 冠军 ----------------

def load_champions() -> dict:
    return _read_json(CHAMPION_PATH, {})


def get_champion(kind: str) -> dict | None:
    return load_champions().get(kind)


def has_valid_champion(kind: str) -> bool:
    """该 kind 是否存在有效冠军(champion.json 中有非空且带 id 的记录)。

    冠军闸门用: 无有效冠军时, 日常选股/ML 榜不得标注为"经验证的推荐/回测最优",
    只能作为"研究观察"展示, 避免把失效/未验证逻辑当成有效冠军误导交易。
    """
    champ = get_champion(kind)
    return bool(champ) and bool(champ.get("id"))


def set_champion(kind: str, exp: dict) -> None:
    champs = load_champions()
    validation = exp.get("split_results", {}).get("validation", {})
    champs[kind] = {
        "id": exp.get("id"),
        "config": exp.get("config"),
        "config_hash": exp.get("config_hash"),
        "hypothesis_family_id": exp.get("hypothesis_family_id"),
        "primary": validation.get("primary"),
        "metrics": validation.get("metrics"),
        "data_fingerprint": validation.get("data_fingerprint"),
        "holdout": exp.get("split_results", {}).get("holdout"),
        "promoted_at": datetime.now().isoformat(timespec="seconds"),
    }
    _write_json(CHAMPION_PATH, champs)


# ---------------- backlog ----------------

def load_backlog() -> list[dict]:
    return _read_json(BACKLOG_PATH, [])


def save_backlog(items: list[dict]) -> None:
    _write_json(BACKLOG_PATH, items)


# ---------------- holdout 文件锁 ----------------

def load_holdout_lock() -> dict:
    return _read_json(HOLDOUT_LOCK_PATH, {
        "lock_start": None, "lock_end": None, "consumed": {}, "consumed_families": {},
    })


def set_holdout_window(lock_start: str, lock_end: str) -> None:
    lock = load_holdout_lock()
    lock["lock_start"] = lock_start
    lock["lock_end"] = lock_end
    lock.setdefault("consumed", {})
    lock.setdefault("consumed_families", {})
    _write_json(HOLDOUT_LOCK_PATH, lock)


def holdout_window_matches(lock_start: str, lock_end: str) -> bool:
    """锁文件窗口是否与本次评估器将使用的窗口完全一致。"""
    lock = load_holdout_lock()
    return lock.get("lock_start") == lock_start and lock.get("lock_end") == lock_end


def holdout_consumed_count(config_hash_str: str) -> int:
    """旧 config_hash 锁计数(兼容历史锁和已消费候选)。"""
    return int(load_holdout_lock().get("consumed", {}).get(config_hash_str, 0))


def family_holdout_consumed_count(family_id: str) -> int:
    family_id = validate_hypothesis_family_id(family_id)
    raw = load_holdout_lock().get("consumed_families", {}).get(family_id, 0)
    return int(raw.get("count", 0)) if isinstance(raw, dict) else int(raw or 0)


def can_consume_holdout(config_hash_str: str, hypothesis_family_id: str | None = None) -> bool:
    """家族和旧配置锁必须都未消费；无 family 仅供旧调用方查询兼容。"""
    if holdout_consumed_count(config_hash_str) > 0:
        return False
    if hypothesis_family_id is None:
        return True
    return family_holdout_consumed_count(hypothesis_family_id) == 0


def record_holdout_consumed(config_hash_str: str, hypothesis_family_id: str | None = None) -> None:
    lock = load_holdout_lock()
    consumed = lock.setdefault("consumed", {})
    consumed[config_hash_str] = int(consumed.get(config_hash_str, 0)) + 1
    now = datetime.now().isoformat(timespec="seconds")
    if hypothesis_family_id is not None:
        family_id = validate_hypothesis_family_id(hypothesis_family_id)
        families = lock.setdefault("consumed_families", {})
        prior = families.get(family_id, {})
        prior_count = int(prior.get("count", 0)) if isinstance(prior, dict) else int(prior or 0)
        families[family_id] = {
            "count": prior_count + 1,
            "config_hash": config_hash_str,
            "consumed_at": now,
        }
    lock["last_consumed_at"] = now
    _write_json(HOLDOUT_LOCK_PATH, lock)
