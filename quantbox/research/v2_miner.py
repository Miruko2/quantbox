# -*- coding: utf-8 -*-
"""v2 矿机（层① 想法矿）：本地小模型的无状态生成循环。

设计前提（2026-08-15 用户硬件约束）：4080 16GB 本地模型（LM Studio /
Ollama 系 OpenAI 兼容端点），上下文越长生成越慢。因此本模块**刻意不用
对话式上下文**——每次生成是一次全新、无状态的调用：

- 「自动清除上下文」天然成立：没有对话可积累；
- 「自动压缩」= **确定性**的摘要截断（批次摘要超预算时从最老条目丢弃，
  聚合计数永远保留）——不让 LLM 自己决定忘掉什么，那不可审计；
- 「agent.md」= `configs/miner_constitution.md` 矿机宪章，每轮恒定注入
  （角色 / 输出契约 / 硬边界 / 模板参数域 / 机制四形状 / 正交性 / 诚实条款）；
- 「记忆」在磁盘：批次摘要 digest（已评估候选的参数 + 死因）逐轮注入，
  生成日志 `generations.jsonl` 全量落盘（格式非法/换皮打回/内部丢弃
  审计可见但按 v2.3 口径不计 N），被评估的规格与层②审计制品按批次归档。

预算闸（提案 §12 裁定，本地模式）：生成次数 + 墙钟小时；美元口径仅在切换
付费 API 时启用。试验计数 N 的登记点在执行壳入口（v2_trial_ledger，
本模块不直接写账本——评估走 run_layer2_gate_suite，它自动登记）。

本模块自身不联网：LLM 客户端只在 generate() 被调用时发请求；测试用
FakeMinerClient 注入，dry-run 全程离线且绝不触碰真实账本与日志目录
（零假设校准探针误写真账本的教训——提案 §11.1 amendments）。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from quantbox.paths import ROOT
from quantbox.research.candidate_spec_v2 import (
    AUDIT_PASSED_SYMBOLS,
    FUNDING_GAP_INTERVALS,
    HISTORY_END,
    earliest_legal_window_start,
    validate_candidate_spec,
)
from quantbox.research.v2_trial_ledger import (
    GlobalTrialLedger,
    is_forbidden_revival,
    is_near_duplicate,
    trial_id_for_spec,
)

MINER_LOG_SCHEMA = 1


class MinerConfigError(ValueError):
    """矿机配置/宪章不合法。fail-closed。"""


class MinerLLMError(RuntimeError):
    """LLM 端点调用失败（连接/超时/HTTP 错误）。"""


class _RateLimited(Exception):
    """内部信号：这次失败像是限流，调用层可以换一把 key 再试。

    刻意**不**继承 `MinerLLMError`——它不该逃出 `OpenAICompatibleClient`，
    逃出去就意味着编排器把一次可恢复的换 key 当成了一次真失败去计连击。
    key 用尽时由 `generate()` 转成 `MinerLLMError`。
    """

    def __init__(
        self, *, status: int, body: str, key_env: str, cause: BaseException
    ) -> None:
        super().__init__(f"rate limited on {key_env or '<no key>'}: HTTP {status}")
        self.status = status
        self.body = body
        self.key_env = key_env
        self.cause = cause


# --------------------------------------------
# 配置
# --------------------------------------------


@dataclass(frozen=True)
class MinerConfig:
    base_url: str = "http://127.0.0.1:1234/v1"
    model: str = "qwen3.8-27b"
    api_key_env: str | None = None  # 环境变量名引用，不落明文（提案 §11.2）
    # 备用 key 的**环境变量名**列表（同 base_url / 同 model，只换凭据）。
    # 用途：云网关按 key 计的时间窗配额（opencode Go plan 的 5 小时限制）用满时
    # 当场切到下一把继续，而不是让整批熔断。轮换只在**确认是限流**时发生
    # （见 `_looks_rate_limited`）——对 400/401/1010 这类真错误轮换等于用第二把
    # key 把同一个 bug 再撞一次，还会把备用配额一起烧掉。
    # 切换后**粘住**（不回退到主 key），否则下一次调用又会先撞一次限流白烧一轮。
    api_key_env_fallbacks: tuple[str, ...] = ()
    max_context_tokens: int = 13459
    max_output_tokens: int = 3000
    max_prompt_tokens: int = 9500
    temperature: float = 0.9
    top_p: float = 0.95
    seed: int | None = None   # LM Studio/OpenAI 兼容端点支持；给了才有复现的可能
    request_timeout_s: int = 600
    max_generations_per_batch: int = 60
    max_wall_hours: float = 12.0
    max_evaluations_per_batch: int = 20  # §2.1 冻结：每批进入层②的候选上限
    max_consecutive_failures: int = 5
    digest_tail_entries: int = 12
    archive_raw_io: bool = True   # 逐轮存 user 提示词与模型原文（§2.1 全量落盘）
    # assistant 预填：在 messages 末尾追加 {"role":"assistant","content":"{"}，
    # 让模型从一个已开口的 JSON 里续写。**这是 qwen3.8-27b 唯一可用的关思考链
    # 手段**（2026-08-16 实测：system `/no_think`、chat_template_kwargs
    # enable_thinking=false、user 末尾 `/no_think`、max_tokens 提到 6000
    # --四种方法全部无效，3000~6000 输出 token 全烧在 reasoning 通道、content
    # 为空、finish_reason=length）。预填后 reasoning_tokens=0、662 tokens 自然
    # 收尾、34s（对比 127s）。换成不需要预填的模型时置 false 即可。
    prefill_json: bool = True
    enabled_hunting_grounds: tuple[str, ...] = ("funding_extreme_reversion",)
    as_of: str = HISTORY_END
    constitution_path: str = "configs/miner_constitution.md"
    log_root: str = "reports/v2_miner_log"
    ledger_path: str = "reports/v2_global_trial_ledger.json"
    data_root: str = "data/crypto_perp/okx"

    def check(self) -> None:
        if self.max_prompt_tokens >= self.max_context_tokens - self.max_output_tokens:
            raise MinerConfigError(
                f"max_prompt_tokens({self.max_prompt_tokens}) 必须 < "
                f"max_context_tokens({self.max_context_tokens}) - "
                f"max_output_tokens({self.max_output_tokens})"
            )
        if self.max_evaluations_per_batch > 20:
            raise MinerConfigError(
                "max_evaluations_per_batch 超过冻结上限 20（提案 §2.1）"
            )
        if not self.enabled_hunting_grounds:
            raise MinerConfigError("enabled_hunting_grounds 为空")


def load_miner_config(path: Path | str) -> MinerConfig:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MinerConfigError(f"miner config unreadable: {exc}") from exc
    raw.pop("_comment", None)
    known = {f.name for f in MinerConfig.__dataclass_fields__.values()}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise MinerConfigError(f"unknown miner config keys: {unknown}")
    cfg = MinerConfig(**raw)
    cfg.check()
    return cfg


# --------------------------------------------
# token 估算与提示词装配（确定性预算打包）
# --------------------------------------------


# 非 CJK 字符的「字符/token」除数。**3.0 是实测标定值，不是拍的**（v2.17）：
# 原值 4.0 让本工作流的提示词被系统性**低估 4.3~4.9%**（8 轮真实调用，
# real/est = 1.0426~1.0486），而 `estimate_tokens` 的整个安全论证依赖它偏高。
# 根因是提示词里的非 CJK 内容大量是 `abs_mark_basis_bps` /
# `edge_monotonic_in_condition_quantile` 这类 snake_case 标识符与 JSON 标点，
# 它们的真实分词密度远差于 4 字符/token。改成 3.0 后同一批提示词变成**高估约
# 6%**（est 7219~7631 vs real 6823~7181），方向恢复正确。
# 换模型/换分词器后应重新标定：跑一次试运转，比对 generations.jsonl 里
# `packing.prompt_tokens_est` 与 `usage.prompt_tokens`。
NON_CJK_CHARS_PER_TOKEN = 3.0
TOKEN_ESTIMATE_SAFETY_FACTOR = 1.15


def estimate_tokens(text: str) -> int:
    """保守 token 估算（无 tiktoken 依赖）：CJK 字符 1 个/字，其余按
    `NON_CJK_CHARS_PER_TOKEN` 字符/token，外加安全系数。

    **必须偏高**：打包宁可少装不可超限（超限 = 端点报错或静默截断，两者都浪费
    一次生成）。这个「偏高」在 v2.17 之前是**假的**--见
    `NON_CJK_CHARS_PER_TOKEN` 的标定注释。
    """
    cjk = sum(1 for ch in text if ord(ch) >= 0x2E80)
    other = len(text) - cjk
    return math.ceil(
        (cjk + other / NON_CJK_CHARS_PER_TOKEN) * TOKEN_ESTIMATE_SAFETY_FACTOR
    )


@dataclass
class DigestEntry:
    seq: int
    spec_id: str
    params_gist: str
    blockers: list[str]

    def to_line(self) -> str:
        verdict = "通过" if not self.blockers else "; ".join(self.blockers)
        return f"#{self.seq} {self.spec_id} [{self.params_gist}] -> {verdict}"


def _params_gist(spec: dict[str, Any]) -> str:
    er = spec.get("entry_rule") or {}
    keys = ("k_periods", "z_threshold", "z_neutral", "max_hold_hours", "stop_fraction")
    parts = [f"{k}={er[k]}" for k in keys if k in er]
    syms = ",".join(spec.get("symbols") or [])
    return f"{'/'.join(parts)} syms={syms}"


def assemble_prompt(
    *,
    constitution: str,
    profile_text: str,
    digest_entries: list[DigestEntry],
    digest_aggregate: dict[str, int],
    near_dup_notes: list[str],
    task_text: str,
    max_prompt_tokens: int,
    prior_death_lines: list[str] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """按优先级打包提示词，返回 (system, user, packing_report)。

    优先级：宪章(system 恒定) > 任务 > 聚合计数 > 本批摘要尾部条目（从最老丢弃）
    > **跨批次死因**（从最老丢弃）> 数据画像（装不下整段丢弃并在报告中声明）。
    全部确定性--同输入同输出。

    跨批次死因（`prior_death_lines`）只给「参数邻域 + 窗口 + 死门名」，
    不含任何绩效数字--与数据画像的分级披露同一口径（提案 §12 Q2）。

    system 末尾追加 "/no_think"（Qwen3 系官方软开关，关思考链省输出额度；
    对其他模型无语义影响）。宪章文件本身保持纯净（它是审计文档），
    运行时技术开关不落宪章。
    """
    system = constitution.rstrip() + "\n\n/no_think"
    budget = max_prompt_tokens - estimate_tokens(system) - estimate_tokens(task_text)
    if budget <= 0:
        raise MinerConfigError(
            "constitution + task 已超出 max_prompt_tokens——上下文装不下最小提示词，"
            "请增大 max_context_tokens 或精简宪章"
        )

    packing: dict[str, Any] = {
        "digest_entries_dropped": 0,
        "profile_included": False,
        "prior_death_lines_kept": 0,
        "prior_death_lines_dropped": 0,
    }

    aggregate_text = "批次聚合: " + json.dumps(
        digest_aggregate, ensure_ascii=False, sort_keys=True
    )
    notes_text = ""
    if near_dup_notes:
        notes_text = "换皮打回记录:\n" + "\n".join(near_dup_notes)

    kept: list[DigestEntry] = []
    for entry in reversed(digest_entries):  # 从最新往最老装
        candidate = [entry, *kept]
        text = "\n".join(e.to_line() for e in candidate)
        if (
            estimate_tokens(aggregate_text) + estimate_tokens(notes_text)
            + estimate_tokens(text) > budget
        ):
            break
        kept = candidate
    packing["digest_entries_dropped"] = len(digest_entries) - len(kept)

    digest_text = ""
    if kept:
        digest_text = "本批已评估候选（新的在前）:\n" + "\n".join(
            e.to_line() for e in reversed(kept)
        )

    # 跨批次死因：在本批摘要之后按剩余预算装，从最老丢
    death_lines = list(prior_death_lines or [])
    used_so_far = (
        estimate_tokens(aggregate_text) + estimate_tokens(notes_text)
        + estimate_tokens(digest_text)
    )
    kept_deaths: list[str] = []
    for line in reversed(death_lines):
        trial = [line, *kept_deaths]
        if used_so_far + estimate_tokens("\n".join(trial)) > budget:
            break
        kept_deaths = trial
    packing["prior_death_lines_kept"] = len(kept_deaths)
    packing["prior_death_lines_dropped"] = len(death_lines) - len(kept_deaths)
    death_text = ""
    if kept_deaths:
        death_text = (
            "以往批次已判死的候选（禁止在这些参数邻域里换窗口重提）:\n"
            + "\n".join(kept_deaths)
        )

    user_parts = [task_text, aggregate_text, notes_text, digest_text, death_text]
    used = estimate_tokens(system) + estimate_tokens(
        "\n\n".join(p for p in user_parts if p)
    )
    remaining = max_prompt_tokens - used
    if estimate_tokens(profile_text) <= remaining:
        user_parts.insert(1, profile_text)
        packing["profile_included"] = True
    user = "\n\n".join(p for p in user_parts if p)
    packing["prompt_tokens_est"] = estimate_tokens(system) + estimate_tokens(user)
    return system, user, packing


# --------------------------------------------
# JSON 提取（对 27B 本地模型的输出容错）
# --------------------------------------------


def _strip_think(text: str) -> str:
    """剥离思考链标签（防御性）。

    LM Studio 对 Qwen3 系通常把思考分离到 reasoning_content，content 干净；
    但部分变体/设置会把 <think>...</think> 混入 content。有开无关 = 思考
    耗尽输出额度、JSON 未生成 -> 返回空串走纠错重试。
    """
    if "</think>" in text:
        return text.split("</think>", 1)[1]
    if "<think>" in text:
        return ""
    return text


def extract_json_object(text: str) -> dict[str, Any] | None:
    """从模型输出提取一个 JSON 对象；失败返回 None（调用方走一次纠错重试）。

    依次尝试：剥思考标签 -> 整体解析 -> 去代码围栏 -> 首个 '{' 起的
    平衡括号扫描（串内感知）。
    """
    text = _strip_think(text.strip())
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        try:
            obj = json.loads("\n".join(lines))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


# --------------------------------------------
# LLM 客户端（OpenAI 兼容；只在 generate() 时联网）
# --------------------------------------------

# 请求身份：本仓库自己的标识，不伪装浏览器（见 OpenAICompatibleClient.generate
# 里那段 403/1010 的实测记录）。
_HTTP_USER_AGENT = "quantbox-v2-miner/1.0"

# 被判为「该换 key」的 HTTP 状态码。429 是标准限流；402 是配额/额度耗尽
# （部分网关用它表达「本计费周期用满」）。
_RATE_LIMIT_STATUSES = frozenset({429, 402})
# 403 既可能是限流也可能是 Cloudflare 指纹拦截（`error code: 1010`，换 key 无用）
# 或权限不足，所以只在响应体明确提到配额/限流时才认。
_RATE_LIMIT_BODY_MARKERS = (
    "rate limit", "rate_limit", "ratelimit", "too many requests",
    "quota", "exceeded", "usage limit", "limit reached", "try again in",
)


def _looks_rate_limited(status: int, body: str) -> bool:
    """这次失败是不是「该换一把 key」？

    保守判据。误判成限流的代价 = 拿备用 key 把同一个真错误再撞一次、
    并且把备用配额一起烧掉；漏判的代价 = 这一轮记 llm_error（可恢复，
    下一轮还会重试）。所以宁可漏判。
    """
    if status in _RATE_LIMIT_STATUSES:
        return True
    if status in (401, 403):
        low = body.lower()
        if "1010" in low:   # Cloudflare 浏览器指纹拦截，换 key 无用
            return False
        return any(marker in low for marker in _RATE_LIMIT_BODY_MARKERS)
    return False


class OpenAICompatibleClient:
    """OpenAI 兼容端点客户端。

    多 key：`api_key_env` 是主 key 的环境变量名，`api_key_env_fallbacks` 是备用。
    只在**确认限流**时前进一格并粘住（同一个 client 实例内），所以一批里最多
    因限流白烧 len(chain) - 1 次调用。用的是哪一把**按环境变量名**落进 usage，
    key 本身永不出现在任何制品里。
    """

    def __init__(self, config: MinerConfig) -> None:
        self.config = config
        self._key_index = 0
        self._rotations = 0

    def _key_env_chain(self) -> list[str]:
        chain = [self.config.api_key_env, *(self.config.api_key_env_fallbacks or ())]
        return [name for name in chain if name]

    def generate(self, system: str, user: str) -> tuple[str, dict[str, int]]:
        chain = self._key_env_chain()
        attempts: list[str] = []
        while True:
            try:
                return self._call_once(system, user, chain)
            except _RateLimited as limited:
                attempts.append(f"{limited.key_env}:{limited.status}")
                if self._key_index + 1 >= len(chain):
                    raise MinerLLMError(
                        "LLM endpoint rate-limited on every configured key "
                        f"({' -> '.join(attempts)}) | body={limited.body}"
                    ) from limited.cause
                self._key_index += 1
                self._rotations += 1

    def _call_once(
        self, system: str, user: str, chain: list[str]
    ) -> tuple[str, dict[str, int]]:
        import os

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            # **必须显式给 User-Agent**（2026-08-18 实测）：urllib 默认发
            # `Python-urllib/3.x`，被 Cloudflare 前置的网关按浏览器指纹拦死
            # ——`HTTP 403` + `body=error code: 1010`，五次连续失败直接熔断整批
            # （本地 LM Studio 没有这一层，所以此前从未暴露）。用自家产品标识
            # 就能通过，实测无需伪装成浏览器 UA；不伪装是有意的，端点侧看到的
            # 身份应当与真实调用方一致。
            "User-Agent": _HTTP_USER_AGENT,
        }
        key_env = chain[self._key_index] if self._key_index < len(chain) else ""
        if key_env:
            key = os.environ.get(key_env, "")
            if key:
                headers["Authorization"] = f"Bearer {key}"
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if self.config.prefill_json:
            # 预填一个左花括号：模型只能续写 JSON 体，思考链被绕过（见 MinerConfig）
            messages.append({"role": "assistant", "content": "{"})
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_output_tokens,
            "stream": False,
        }
        if self.config.seed is not None:
            payload["seed"] = int(self.config.seed)
        req = urllib.request.Request(
            self.config.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.request_timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # **把响应体带上**（v2.18）：LM Studio 的 4xx 响应体通常直接写着原因
            # （模型未加载 / 上下文溢出 / 参数不合法），而原实现只留下
            # 「HTTP Error 400: Bad Request」——实测批次 6 因此完全无法定位，
            # 只能靠猜。诊断信息在手边却被丢掉是最不该省的地方。
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:600]
            except Exception:  # noqa: BLE001 读不出来也不能盖掉原始异常
                detail = "<response body unreadable>"
            if _looks_rate_limited(exc.code, detail):
                # 交给 generate() 决定换不换 key。这里不直接换：换 key 的策略
                # （粘住 / 用尽即报错）属调用层，单次请求只负责判断与如实上报。
                raise _RateLimited(
                    status=exc.code, body=detail, key_env=key_env, cause=exc
                ) from exc
            raise MinerLLMError(
                f"LLM endpoint call failed: {exc} | body={detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            raise MinerLLMError(f"LLM endpoint call failed: {exc}") from exc
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise MinerLLMError(f"unexpected completion payload shape: {exc}") from exc
        usage_raw = body.get("usage") or {}
        # `reasoning_tokens` 与 `finish_reason` 必须落盘（v2.17 补）：v114 那个
        # 「思考链关不掉」的失效模式签名就是这两个字段--content 空、
        # completion_tokens 3000~6000 全烧在 reasoning 通道、finish_reason=length。
        # 不记它们，下次复发只能从「format_invalid + token 数偏大」去**推断**，
        # 而 `prefill_json` 是否还有效是每次换模型/改宪章都要重新回答的问题。
        details = usage_raw.get("completion_tokens_details") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0)),
            "reasoning_tokens": int(details.get("reasoning_tokens", 0) or 0),
            "finish_reason": str(
                (body.get("choices") or [{}])[0].get("finish_reason") or ""
            ),
        }
        text = str(content)
        if self.config.prefill_json and not text.lstrip().startswith("{"):
            # 把预填掉的左花括号补回去，下游 extract_json_object 无需知道预填
            # 这件事；模型自己又吐了一个 `{` 时不重复补。
            text = "{" + text
        # 端点 usage 误报的一致性检查（v119 实测：completion_tokens=1 却成功
        # 产出完整规格，1 个 token 不可能承载一份规格，疑与前缀缓存/推测解码
        # 有关）。它不影响判决，但 token_totals 会被低报--而估算刚校准过
        # （±6%），报数低于估算的 1/3 只能是端点错了。处置：**不改端点给的数**
        # （那是事实），只加怀疑标注，让低报在制品里可见而不是被静默接受。
        usage["completion_tokens_suspect"] = (
            usage["completion_tokens"] * 3 < estimate_tokens(text)
        )
        # 用的是哪一把 key（**只记环境变量名，绝不记 key**）+ 本批已轮换几次。
        # 不记它的话，「为什么某几轮的配额突然又够了」在制品里无法解释；
        # 而 rotations 单调上涨是「主 key 已经用满」的直接证据。
        usage["api_key_env"] = key_env
        usage["api_key_rotations"] = self._rotations
        return text, usage


class FakeMinerClient:
    """离线假客户端：dry-run 与测试用。responses 可为字符串列表（循环取）
    或 callable(seq) -> str。记录每次 (system, user) 供断言。"""

    def __init__(self, responses: list[str] | Callable[[int], str]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> tuple[str, dict[str, int]]:
        self.calls.append((system, user))
        seq = len(self.calls)
        if callable(self.responses):
            text = self.responses(seq)
        else:
            text = self.responses[(seq - 1) % len(self.responses)]
        return text, {
            "prompt_tokens": estimate_tokens(system + user),
            "completion_tokens": estimate_tokens(text),
            # 假客户端没有思考链，但键必须齐--否则「reasoning_tokens 缺失」与
            # 「reasoning_tokens 为 0」在制品里长得一样，而前者是没测、后者是测了
            "reasoning_tokens": 0,
            "finish_reason": "stop",
            # 假客户端的 token 数由 estimate_tokens 生成，恒自洽；键保持与真实
            # 客户端对齐，dry-run 制品与真批次制品 schema 才是同一份。
            "completion_tokens_suspect": False,
            # 离线不带凭据，但键要齐（同 reasoning_tokens 那条理由）
            "api_key_env": "",
            "api_key_rotations": 0,
        }


# --------------------------------------------
# 数据画像（分级披露：统计与边界，不含任何绩效数字——提案 §12 Q2）
# --------------------------------------------


def _ohlcv_basis_coverage(sym_dir: Path, as_of_ts: pd.Timestamp) -> dict[str, Any]:
    """该币 ohlcv/basis 的覆盖度（首末 bar + 根数），截至 as_of。

    为什么必须进画像（v2.16 补）：截面模板要求 `symbols >= 8`，而画像原先**只有
    funding 统计**--矿机没有任何办法知道 24 个白名单币里哪些有足够历史，于是五批
    实测里它一直在 8 个币附近打转、24 个币的池子从没用超过 8 个。那不是它保守，
    是它在盲选。`first_bar` 是**硬约束性质的边界**：回测窗口起点早于某币的
    `first_bar`，那个币在窗口内就没有数据，篮子会少一条腿或整次调仓被跳过。

    只给覆盖度（时间与根数），不给任何价格/收益/绩效数字。
    """
    out: dict[str, Any] = {}
    for key, fname in (("ohlcv", "ohlcv_1h.parquet"), ("basis", "basis_1h.parquet")):
        path = sym_dir / fname
        if not path.exists():
            out[f"{key}_bars"] = 0
            out[f"{key}_first"] = None
            continue
        try:
            idx = pd.to_datetime(pd.read_parquet(path, columns=[]).index, utc=True)
        except (OSError, ValueError, KeyError):
            out[f"{key}_bars"] = 0
            out[f"{key}_first"] = None
            continue
        idx = idx[idx <= as_of_ts]
        out[f"{key}_bars"] = int(len(idx))
        out[f"{key}_first"] = str(idx.min())[:10] if len(idx) else None
    return out


def build_data_profile(
    config: MinerConfig, *, root: Path | None = None
) -> dict[str, Any]:
    """按批次构建数据画像：白名单各币 funding 的基础统计（截至 as_of）、
    ohlcv/basis 覆盖度、已登记空洞、历史截止。只读本地语料，不联网。
    绩效数字一律不出现。
    """
    base = (root if root is not None else ROOT) / config.data_root
    as_of_ts = pd.Timestamp(config.as_of, tz="UTC")
    symbols: dict[str, Any] = {}
    for sym in sorted(AUDIT_PASSED_SYMBOLS):
        sym_dir = base / f"{sym}-USDT-SWAP"
        coverage = _ohlcv_basis_coverage(sym_dir, as_of_ts)
        fpath = sym_dir / "funding.parquet"
        if not fpath.exists():
            symbols[sym] = {"funding_available": False, **coverage}
            continue
        df = pd.read_parquet(fpath)
        # 真实语料：rate/source 两列 + datetime 索引（2026-08-15 实测）；
        # 兼容测试语料的 ts/rate 两列。费率列优先按名取，时间戳优先取索引。
        if "rate" in df.columns:
            rate = df["rate"].astype(float)
        elif pd.api.types.is_float_dtype(df.dtypes.iloc[0]):
            rate = df.iloc[:, 0].astype(float)
        else:
            rate = df.iloc[:, 1].astype(float)
        if pd.api.types.is_datetime64_any_dtype(df.index):
            ts = pd.Series(df.index)
        else:
            ts = pd.Series(df[df.columns[0]])
            ts = pd.to_datetime(ts, utc=True)
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize("UTC")
        else:
            ts = ts.dt.tz_convert("UTC")
        # 布尔掩码转 numpy 数组做位置索引：ts（RangeIndex）与 rate
        # （原 DatetimeIndex）的 Series 索引不可对齐，Series 掩码会抛错。
        mask = (ts <= as_of_ts).to_numpy()
        rate = rate.iloc[mask]
        ts_kept = ts.to_numpy()[mask]
        symbols[sym] = {
            **coverage,
            "funding_available": True,
            "n_periods": int(len(rate)),
            "first": str(ts_kept.min()) if len(rate) else None,
            "last": str(ts_kept.max()) if len(rate) else None,
            "rate_mean": round(float(rate.mean()), 8) if len(rate) else None,
            "rate_std": round(float(rate.std(ddof=1)), 8) if len(rate) > 1 else None,
            "rate_abs_max": round(float(rate.abs().max()), 6) if len(rate) else None,
        }
    from quantbox.research.v2_orthogonality import V1_SINGLE_COIN_MECHANISM_TAGS

    return {
        "kind": "v2_miner_data_profile",
        "schema_version": MINER_LOG_SCHEMA,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "as_of": config.as_of,
        "history_end": HISTORY_END,
        "funding_gap_intervals": [list(g) for g in FUNDING_GAP_INTERVALS],
        "symbols": symbols,
        # 已死机理清单（v2.9）：29 个 v1 单币家族的机理标签，分级披露口径
        # --只给机制名与结局，不给任何绩效数字（提案 §12 Q2）。
        "v1_dead_mechanism_tags": {
            tag: list(families)
            for tag, families in V1_SINGLE_COIN_MECHANISM_TAGS.items()
        },
    }


def profile_to_prompt_text(profile: dict[str, Any]) -> str:
    """紧凑渲染数据画像（预算装不下时整段丢弃，见 assemble_prompt）。"""
    lines = ["数据画像（统计与边界，非绩效）:"]
    lines.append(
        "funding 空洞: "
        + "; ".join(a + " ~ " + b for a, b in profile["funding_gap_intervals"])
    )
    dead = profile.get("v1_dead_mechanism_tags") or {}
    if dead:
        lines.append(
            "v1 已试过并判死/未通过的机理（单币 1h，29 个家族，别再换个名字重提）: "
            + "; ".join(f"{tag}({len(fams)} 个)" for tag, fams in sorted(dead.items()))
        )
    avail = [s for s, v in profile["symbols"].items() if v.get("funding_available")]
    lines.append(f"funding 可用币 {len(avail)} 个: {' '.join(avail)}")
    for sym in avail:
        v = profile["symbols"][sym]
        lines.append(
            f"  {sym}: n={v['n_periods']} mean={v['rate_mean']} std={v['rate_std']} "
            f"absmax={v['rate_abs_max']} last={v['last']}"
        )
    # basis 覆盖度按**上市日**分组渲染（v2.16）：截面模板选币集与窗口起点是
    # 耦合的--窗口起点早于某币的首个 bar，那个币在窗口内就没数据。分组比逐币
    # 罗列省 token，且直接给出「窗口从哪天起才有 N 个币可用」这个决策量。
    # **按最早合法起点夹一次**（v2.17 实测逼出来的）：13 个币的 basis 从
    # 2021-01-01 就有，但任何早于 funding 空洞次日的起点都会被规格闸判「压空洞」。
    # 不夹的后果实测过：模型照着「自 2021-01-01 起可用 +13」去选 2021 年的起点，
    # 一轮里 7/10 的拒因都是压空洞——画像说的是真话，却是**不可用的**真话，
    # 而它与宪章的窗口规则直接冲突。给生效值才不会自相矛盾。
    #
    # **v2.31 裁定（2026-08-22）：这次夹取继续保留，且现在是一个显式决定。**
    # 起因是 `window_corpus_audit` 查明这条夹取的副作用比原意大——它把 funding
    # 空洞**之前**的段 0（`2021-01-01~2022-02-22`，417 天 / 19 币）也一起藏起来了，
    # 而规格闸其实**放行**那个窗口（实测 `validate_candidate_spec` 零错误）。
    # 所以段 0 从未被搜索过不是因为它非法，是因为矿机从没见过它。
    #
    # 审计完段 0 之后仍然选择不放开，理由是算术而不是偏好（详见
    # `CRYPTO_BRIEF_HANDOFF.md` §3.13）：
    #   ① 段 0 没有 Binance metrics（源边界 2021-12-01），OI / 主动流 / 大户比率
    #      那一族在那里的可用子窗口只有 23~53 天，全部过不了门 7；
    #   ② 四个冻结调仓档（24/48/72/168h）在段 0 的事件密度分别是 1.0 及以下，
    #      而下一候选登记后的前瞻 N=87（当前账本 N=86）对应门槛密度 1.031/天 ——
    #      **三个已实现的截面模板一个档都
    #      进不去**；
    #   ③ 于是段 0 唯一装得下的实现模板是单币 funding 择时，而它正是"5 个参数化
    #      下门 7 全灭"的那一族，门 4 还要跟已拒的 funding carry 家族比对。
    # 放开夹取只会让矿机在段 0 上提注定被注册前闸拦掉的规格，白烧生成额度——
    # 与 v2.17 那次"真话但不可用"是同一个坑，只是方向相反。
    #
    # **重开条件**（满足才回来改这里，且必须连同 §3.13 一起更新）：出现一个
    # OKX 原生输入、事件密度 >= 段 0 当时的门槛密度（用
    # `research_window_planner.min_viable_event_density` 算，别手填）、且能过门 4
    # 的机制。届时放开的正确做法不是删掉这个 floor，而是**把段 0 连同它的三条
    # 约束一起写进画像**（可用币 19 / 无 metrics / 密度下界），否则矿机拿到的又是
    # 一个不可用的真话。
    floor = earliest_legal_window_start()
    by_first: dict[str, list[str]] = {}
    for sym, v in profile["symbols"].items():
        first = v.get("basis_first")
        if first:
            by_first.setdefault(max(first, floor), []).append(sym)
    if by_first:
        lines.append(
            f"basis 覆盖度（截面模板用；已按最早合法起点 {floor} 夹过——"
            "更早的起点会撞 funding 空洞被规格闸拒）。窗口起点必须 >= 所选币的"
            "这个日期，否则该币在窗口内无数据、篮子会少腿或整次调仓被跳过:"
        )
        cumulative = 0
        for first in sorted(by_first):
            syms = sorted(by_first[first])
            cumulative += len(syms)
            lines.append(
                f"  自 {first} 起可用 +{len(syms)}（累计 {cumulative}）: "
                + " ".join(syms)
            )
    return "\n".join(lines)


# --------------------------------------------
# 批次循环
# --------------------------------------------


def _default_evaluate(
    spec: dict[str, Any], *, as_of: str, ledger: GlobalTrialLedger, code_commit: str
) -> dict[str, Any]:
    from quantbox.research.v2_layer2_gates import run_layer2_gate_suite

    return run_layer2_gate_suite(
        spec, as_of=as_of, trial_ledger=ledger, code_commit=code_commit
    )


def _git_head() -> str:
    from quantbox.core.provenance import resolve_code_commit_str

    return resolve_code_commit_str()


def _blocker_prefix(blocker: str) -> str:
    return blocker.split("(", 1)[0]


# 执行壳崩溃的 blocker 前缀（run_batch 的异常路径写死的那个）
CRASH_BLOCKER_PREFIX = "execution_shell_error"


def _is_tool_crash_only(blockers: list[str]) -> bool:
    """该规格的 blockers 是否**全部**只是执行壳崩溃（= 没有任何门给过判决）。

    只要混有一条真门的 blocker，就说明它被评价过、属正常判死，不走本豁免。
    """
    return bool(blockers) and all(
        _blocker_prefix(str(b)) == CRASH_BLOCKER_PREFIX for b in blockers
    )


def run_batch(
    config: MinerConfig,
    *,
    client: Any | None = None,
    evaluate_fn: Callable[..., dict[str, Any]] | None = None,
    root: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """跑一个挖矿批次。返回批次报告（同时落盘 batch_report.json）。

    dry_run=True：强制使用假客户端与**隔离的**临时账本/日志目录，
    绝不触碰 config 指向的真实账本与 log_root（校准探针污染教训）。
    """
    base = root if root is not None else ROOT
    config.check()

    if dry_run:
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="v2_miner_dry_run_"))
        log_root = tmp / "v2_miner_log"
        ledger_path = tmp / "ledger.json"
        if client is None:
            client = FakeMinerClient(_canned_spec)
    else:
        log_root = base / config.log_root
        ledger_path = base / config.ledger_path

    constitution_file = base / config.constitution_path
    if not constitution_file.exists():
        raise MinerConfigError(f"constitution not found: {constitution_file}")
    constitution = constitution_file.read_text(encoding="utf-8")

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    batch_dir = log_root / f"batch_{batch_id}"
    specs_dir = batch_dir / "specs"
    audits_dir = batch_dir / "audits"
    specs_dir.mkdir(parents=True, exist_ok=True)
    audits_dir.mkdir(parents=True, exist_ok=True)
    generations_path = batch_dir / "generations.jsonl"
    raw_dir = batch_dir / "raw"
    if config.archive_raw_io:
        raw_dir.mkdir(parents=True, exist_ok=True)

    profile = build_data_profile(config, root=base)
    profile_text = profile_to_prompt_text(profile)
    (batch_dir / "profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 跨批次记忆底稿：以往所有批次被评估过的规格 + 它们的判决。
    # 判决从同批 audits/<spec_id>.json 取（blockers 非空 = 已死）。缺审计的按
    # 「未知」处理：只进换皮检查，不进复活锁--宁可漏拦一次，不可凭猜判死。
    existing_specs: list[dict[str, Any]] = []
    dead_specs: list[dict[str, Any]] = []
    crashed_specs: list[dict[str, Any]] = []
    prior_death_lines: list[str] = []
    for old in sorted(log_root.glob("batch_*/specs/*.json")):
        try:
            prior = json.loads(old.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue  # 旧批次损坏文件不阻断新批次，但也不作为换皮证据
        existing_specs.append(prior)
        audit_path = old.parent.parent / "audits" / old.name
        try:
            prior_blockers = list(
                (json.loads(audit_path.read_text(encoding="utf-8")).get("blockers") or [])
            )
        except (OSError, json.JSONDecodeError):
            continue
        if prior_blockers:
            # **崩溃不是判决**（v2.16）：只带 `execution_shell_error` 的规格没有
            # 被任何一道门评价过，它记录的是**我们的引擎**在那个 commit 上的状态。
            # 把它当已死会让自己的缺件永久封杀一个方向--实测踩到过：批次 3 的
            # 「8 币 / 72h / 每边 1 腿」截面规格崩在「门 7 当时没有篮子口径」上，
            # 而那一格恰是唯一 edge/cost 到过 2.18 的方向；补件后同规格在隔离
            # 环境重跑是**通过**门 7 的。它却因为崩溃进了复活锁的已死集。
            #
            # 放开它安全吗（为什么不会白烧 N）：完全相同的规格会被**近重复检查**
            # 在评估前打回，不计 N；只有真的换了窗口才会进评估，而那是正常成本。
            # 且崩溃时账本已按 v2.3 语义计过 N，同 trial_id 重跑幂等、不会重复计。
            if _is_tool_crash_only(prior_blockers):
                crashed_specs.append(prior)
                continue
            dead_specs.append(prior)
            # 跨批次死因记忆（分级披露：参数邻域 + 死门名，**无任何绩效数字**）
            prior_death_lines.append(
                f"已死 {prior.get('spec_id')} [{_params_gist(prior)}] "
                f"窗口 {(prior.get('backtest_window') or {}).get('start')}~"
                f"{(prior.get('backtest_window') or {}).get('end')} -> "
                + "; ".join(_blocker_prefix(b) for b in prior_blockers)
            )

    if client is None:
        client = OpenAICompatibleClient(config)
    ledger = GlobalTrialLedger.load(ledger_path)
    if evaluate_fn is None:
        evaluate_fn = _default_evaluate
    code_commit = _git_head()

    digest_entries: list[DigestEntry] = []
    near_dup_notes: list[str] = []
    aggregate = {
        "evaluated": 0, "format_invalid": 0, "spec_gate_rejected": 0,
        "near_duplicate": 0, "forbidden_revival": 0, "no_idea": 0, "llm_error": 0,
    }
    gate_deaths: dict[str, int] = {}
    verdicts: list[dict[str, Any]] = []
    token_totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    consecutive_failures = 0
    generations = 0
    rounds_without_profile = 0
    started = time.monotonic()
    stop_reason = "budget_generations"

    def _log(record: dict[str, Any]) -> None:
        with generations_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _archive_io(seq: int, stage: str, user_prompt: str, completion: str) -> None:
        """逐轮存 user 提示词与模型原文（system = 宪章，全批恒定，单独存一份）。

        没有原文就没法回答「矿机为什么产垃圾」--而这正是胜任力试运转要看的东西。
        本地磁盘便宜，token 成本为零，没有理由只留 400 字的 raw_head。
        """
        if not config.archive_raw_io:
            return
        (raw_dir / f"g{seq:03d}_{stage}.json").write_text(
            json.dumps(
                {"seq": seq, "stage": stage, "user_prompt": user_prompt,
                 "completion": completion},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )

    while True:
        if generations >= config.max_generations_per_batch:
            stop_reason = "budget_generations"
            break
        if time.monotonic() - started > config.max_wall_hours * 3600:
            stop_reason = "budget_wall_clock"
            break
        if aggregate["evaluated"] >= config.max_evaluations_per_batch:
            stop_reason = "evaluations_full"
            break
        if consecutive_failures >= config.max_consecutive_failures:
            stop_reason = "llm_unavailable"
            break

        generations += 1
        seq = generations
        ground = config.enabled_hunting_grounds[
            (seq - 1) % len(config.enabled_hunting_grounds)
        ]
        task = (
            f"本批第 {seq} 次生成。请严格按宪章产出 1 个 {ground} 候选规格 JSON"
            "（spec_id/created_at 由系统注入，无需提供）。没有合格想法就输出 "
            '{"no_idea": true}。'
        )
        if config.prefill_json:
            # 与客户端的 assistant 预填配套：告诉模型开头的 `{` 已经替它写好了，
            # 直接从第一个字段续写。开关关掉时这句话不出现（否则是错的指令）。
            task += (
                "\n注意：你的回复已被预填了开头的 `{`，请直接从第一个字段名开始"
                "续写，不要重复输出左花括号，不要任何解释文字或代码围栏。"
            )
        system, user, packing = assemble_prompt(
            constitution=constitution,
            profile_text=profile_text,
            digest_entries=digest_entries[-config.digest_tail_entries:],
            digest_aggregate=aggregate,
            near_dup_notes=near_dup_notes[-5:],
            task_text=task,
            max_prompt_tokens=config.max_prompt_tokens,
            prior_death_lines=prior_death_lines,
        )
        if not packing.get("profile_included"):
            rounds_without_profile += 1

        record: dict[str, Any] = {
            "seq": seq, "batch_id": batch_id, "ground": ground,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "packing": packing,
        }
        if config.archive_raw_io and not (batch_dir / "system_prompt.txt").exists():
            (batch_dir / "system_prompt.txt").write_text(system, encoding="utf-8")
        try:
            text, usage = client.generate(system, user)
            _archive_io(seq, "first", user, text)
            token_totals["prompt_tokens"] += usage.get("prompt_tokens", 0)
            token_totals["completion_tokens"] += usage.get("completion_tokens", 0)
            token_totals["reasoning_tokens"] += usage.get("reasoning_tokens", 0)
            # 逐轮记 usage：`reasoning_tokens > 0` 或 `finish_reason == "length"`
            # 就是 v114 那个「思考链关不掉」的签名，必须在制品里直接看得见
            record["usage"] = dict(usage)
            consecutive_failures = 0
        except MinerLLMError as exc:
            consecutive_failures += 1
            aggregate["llm_error"] += 1
            _log({**record, "outcome": "llm_error", "error": str(exc)})
            continue

        spec = extract_json_object(text)
        if spec is None:
            # 一次纠错重试（仍计一次生成；格式非法不进账本，v2.3）
            repair_task = task + "\n上一次输出不是合法 JSON 对象，请只输出 JSON。"
            system2, user2, _pk = assemble_prompt(
                constitution=constitution, profile_text=profile_text,
                digest_entries=digest_entries[-config.digest_tail_entries:],
                digest_aggregate=aggregate, near_dup_notes=near_dup_notes[-5:],
                task_text=repair_task, max_prompt_tokens=config.max_prompt_tokens,
                prior_death_lines=prior_death_lines,
            )
            generations += 1
            try:
                text2, usage2 = client.generate(system2, user2)
                _archive_io(seq, "repair", user2, text2)
                token_totals["prompt_tokens"] += usage2.get("prompt_tokens", 0)
                token_totals["completion_tokens"] += usage2.get("completion_tokens", 0)
                token_totals["reasoning_tokens"] += usage2.get("reasoning_tokens", 0)
                record["usage_repair"] = dict(usage2)
                spec = extract_json_object(text2)
            except MinerLLMError as exc:
                consecutive_failures += 1
                aggregate["llm_error"] += 1
                _log({**record, "outcome": "llm_error",
                      "error": str(exc), "stage": "repair"})
                continue

        if spec is None:
            aggregate["format_invalid"] += 1
            _log({**record, "outcome": "format_invalid", "raw_head": text[:400]})
            continue
        if spec.get("no_idea") is True:
            aggregate["no_idea"] += 1
            _log({**record, "outcome": "no_idea"})
            continue

        spec["spec_id"] = f"miner_{batch_id}_g{seq:03d}"
        spec["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record["spec"] = spec

        # 规格闸**绝不允许**带走整个批次（v2.17 实测：模型把 `check_method` 写成
        # 对象，闸门里 `x not in FROZEN_SET` 抛 TypeError -> 整批崩 -> 批次报告
        # 写不出来 -> 总止损的连击计数器（读 batch_report.json）看不见这一批，
        # 与 v2.14 修过的漏口同一条链）。闸门内部已补类型闸，这里是纵深防御：
        # 输入是不可信的 LLM 输出，任何未预料的异常都当「规格闸拒绝」处理，
        # 并把异常类型记进制品，不静默。
        try:
            errors = validate_candidate_spec(spec)
        except Exception as exc:  # noqa: BLE001 不可信输入，任何异常都不许上浮
            errors = [f"spec_gate_crashed({type(exc).__name__}): {exc}"]
        if errors:
            aggregate["spec_gate_rejected"] += 1
            _log({**record, "outcome": "spec_gate_rejected", "errors": errors})
            near_dup_notes.append(f"#{seq} 规格闸拒绝: {errors[0]}")
            continue

        dup, dup_of = is_near_duplicate(spec, existing_specs)
        if dup:
            aggregate["near_duplicate"] += 1
            _log({**record, "outcome": "near_duplicate", "duplicate_of": dup_of})
            near_dup_notes.append(f"#{seq} 与 {dup_of} 近重复，已打回")
            continue

        # 跨批次复活锁：已死参数邻域换个窗口再来一次 -> 评估前打回（不计 N）
        revival, revival_of = is_forbidden_revival(spec, dead_specs)
        if revival:
            aggregate["forbidden_revival"] += 1
            _log({**record, "outcome": "forbidden_revival", "revival_of": revival_of})
            near_dup_notes.append(
                f"#{seq} 与已死 {revival_of} 同参数邻域（换窗口不算新想法），已打回"
            )
            continue

        # 进入执行壳 = 一次试验（账本由层②套件自动登记，幂等）
        aggregate["evaluated"] += 1
        (specs_dir / f"{spec['spec_id']}.json").write_text(
            json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        existing_specs.append(spec)
        try:
            audit = evaluate_fn(
                spec, as_of=config.as_of, ledger=ledger, code_commit=code_commit
            )
        except Exception as exc:  # 执行壳 fail-closed 异常也是判决信息
            audit = {"blockers": [f"execution_shell_error({type(exc).__name__})"],
                     "error_detail": str(exc)}
            # 层②套件的账本登记在成功路径末尾，崩了就没登记；但这个规格**确实
            # 进过执行壳**（v2.3 的 N 语义），必须登记，否则：① N 少算（下游候选
            # 的 DSR 门槛被放水）；② 编排器对账会报
            # LEDGER_RECONCILIATION_MISSING，一个崩掉的候选就把整批注册卡死。
            # 保守方向：宁可多计 N（更严），不可漏计。
            ledger.record(
                spec, source="miner",
                stats={"execution_shell_error": type(exc).__name__},
                blockers=audit["blockers"],
            )
        (audits_dir / f"{spec['spec_id']}.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        blockers = list(audit.get("blockers") or [])
        for b in blockers:
            gate_deaths[_blocker_prefix(b)] = gate_deaths.get(_blocker_prefix(b), 0) + 1
        digest_entries.append(DigestEntry(
            seq=seq, spec_id=spec["spec_id"],
            params_gist=_params_gist(spec), blockers=blockers,
        ))
        verdicts.append({
            "spec_id": spec["spec_id"], "trial_id": trial_id_for_spec(spec),
            "blockers": blockers, "eligible_for_validation": not blockers,
        })
        _log({**record, "outcome": "evaluated", "blockers": blockers})

    spec_gate_attempts = (
        aggregate["evaluated"] + aggregate["spec_gate_rejected"]
        + aggregate["format_invalid"]
    )
    submitted = aggregate["evaluated"] + aggregate["near_duplicate"]
    report = {
        "kind": "v2_miner_batch_report",
        "schema_version": MINER_LOG_SCHEMA,
        "batch_id": batch_id,
        "dry_run": dry_run,
        "code_commit": code_commit,
        # —— 生成器身份（§12 小项「温度入批次描述符」的兑现）——
        # 没有这一段，批次制品说不出「这批候选是哪个模型、什么温度、哪版宪章
        # 生成的」，事后无法复核也无法在换模型后解释产出变化。
        "generator": {
            "model": config.model,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "seed": config.seed,
            "prefill_json": config.prefill_json,
            "client": type(client).__name__,
            # 凭据链**只记环境变量名**（key 永不进制品）。有它才能解释
            # 「这批的某几轮为什么换了配额」，也让「主 key 长期用满」这件事
            # 在批次层可见而不是只藏在逐轮 usage 里。
            "api_key_env_chain": [
                n for n in (config.api_key_env, *(config.api_key_env_fallbacks or ()))
                if n
            ],
            "api_key_rotations": getattr(client, "_rotations", 0),
            "max_context_tokens": config.max_context_tokens,
            "max_prompt_tokens": config.max_prompt_tokens,
            "max_output_tokens": config.max_output_tokens,
            "constitution_path": config.constitution_path,
            "constitution_sha256": hashlib.sha256(
                constitution.encode("utf-8")
            ).hexdigest(),
            "as_of": config.as_of,
            "enabled_hunting_grounds": list(config.enabled_hunting_grounds),
            "budget": {
                "max_generations_per_batch": config.max_generations_per_batch,
                "max_wall_hours": config.max_wall_hours,
                "max_evaluations_per_batch": config.max_evaluations_per_batch,
            },
            "reproducibility_note": (
                "本地模型 temperature>0 且未给 seed 时逐轮输出不可复现；"
                "复现的是**流程与判决**（同一规格进执行壳必得同一审计），不是生成物"
                if config.seed is None else
                "seed 已给：同端点同模型同版本下生成物可复现（不保证跨版本）"
            ),
        },
        "stop_reason": stop_reason,
        "generations": generations,
        "wall_seconds": round(time.monotonic() - started, 1),
        "counts": aggregate,
        # —— Q5 矿机质量诊断字段（提案 §12 裁定）——
        # 分母口径显式写出，免得读数的人各猜一套：
        # spec_gate_pass_rate 分母 = 进过规格闸的产出（评估 + 闸拒 + 格式非法）；
        # near_duplicate_rate 分母 = 过了规格闸并提交的（评估 + 近重复）--
        # 早先版本用了 spec_gate_attempts 作分母，而 near_duplicate 不在其中，
        # 分子不属于分母的比率是没有意义的，已修。
        "rate_denominators": {
            "spec_gate_attempts": spec_gate_attempts,
            "submitted_after_spec_gate": submitted,
        },
        "spec_gate_pass_rate": (
            round(aggregate["evaluated"] / spec_gate_attempts, 4)
            if spec_gate_attempts else None
        ),
        "near_duplicate_rate": (
            round(aggregate["near_duplicate"] / submitted, 4) if submitted else None
        ),
        # 画像装不进上下文的轮次：全批都装不进 = 矿机在盲写，报告必须说出来
        "rounds_without_data_profile": rounds_without_profile,
        "profile_never_fit": bool(generations and rounds_without_profile >= generations),
        "gate_death_distribution": dict(sorted(gate_deaths.items())),
        # 崩溃过、因此**不**进复活锁已死集的往批规格（v2.16）。崩溃是引擎在某个
        # commit 上的状态，不是门给出的判决--但豁免必须可见：如果这里长期非空，
        # 说明有方向靠自己的缺件躲开了检验，需要人工把它们重跑一遍。
        "prior_crashed_specs_not_revival_locked": sorted(
            str(s.get("spec_id")) for s in crashed_specs
        ),
        "token_totals": token_totals,
        "tokens_per_evaluated": (
            round(
                (token_totals["prompt_tokens"] + token_totals["completion_tokens"])
                / aggregate["evaluated"], 1
            )
            if aggregate["evaluated"] else None
        ),
        "verdicts": verdicts,
        "survivors": [v["spec_id"] for v in verdicts if v["eligible_for_validation"]],
        "eligible_for_validation": bool(verdicts) and any(
            v["eligible_for_validation"] for v in verdicts
        ),
        "eligible_for_holdout": False,
        "eligible_for_promotion": False,
        "artifacts": {
            "batch_dir": str(batch_dir),
            "generations_jsonl": str(generations_path),
            "profile": str(batch_dir / "profile.json"),
            "system_prompt": (
                str(batch_dir / "system_prompt.txt") if config.archive_raw_io else None
            ),
            "raw_io_dir": str(raw_dir) if config.archive_raw_io else None,
        },
    }
    (batch_dir / "batch_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def _canned_spec(seq: int) -> str:
    """dry-run 用 canned 合法规格（参数随 seq 变化避免换皮打回）。"""
    spec = {
        "hunting_ground": "funding_extreme_reversion",
        "symbols": ["BTC", "ETH", "SOL"],
        "entry_rule": {
            "description": "dry-run canned funding reversion spec",
            "data_inputs": ["ohlcv_1h", "funding"],
            "leverage": 5, "stop_fraction": 0.5,
            "k_periods": 4 + (seq % 6), "z_threshold": 2.0 + 0.1 * seq,
            "z_neutral": 0.5, "max_hold_hours": 72,
        },
        "exit_rule": {"description": "z_neutral 回归或时间止损"},
        "cost_assumption": {"taker_bps": 5, "slippage_bps": 5,
                            "funding": "settled_per_8h"},
        "economic_mechanism": "dry-run: crowded positions pay to unwind",
        "falsifiable_prediction": {
            "statement": "edge concentrates in top |z| tercile",
            "check_method": "edge_increases_in_entry_abs_z",
        },
        "orthogonality_claim": "timing key is funding extremity, not price returns",
        "backtest_window": {"start": "2022-03-01", "end": "2025-08-31"},
    }
    return json.dumps(spec, ensure_ascii=False)


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_miner_config(ROOT / "configs" / "miner_config.json")
    rep = run_batch(cfg, dry_run=True)
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    sys.exit(0)
