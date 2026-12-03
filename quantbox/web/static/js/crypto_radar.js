/* ---------- Crypto 启动雷达（只读不可变报告） ---------- */
const CR_STATE = {
  starting: ["启动中", "#3fb950"],
  watch: ["观察", "#58a6ff"],
  overheated: ["过热", "#d29922"],
  insufficient_data: ["数据不足", "#8b949e"],
};
const CR_STATUS = {
  ok: ["完整", "#3fb950"], degraded: ["部分降级", "#d29922"],
  empty: ["空币池", "#8b949e"], failed: ["运行失败", "#f85149"],
  absent: ["尚未运行", "#8b949e"], stale: ["报告过期", "#d29922"],
  invalid: ["报告校验失败", "#f85149"],
};
function crPct(v) { return v==null||isNaN(v) ? "-" : `${v>=0?"+":""}${(Number(v)*100).toFixed(2)}%`; }
function crNum(v, d=2) { return v==null||isNaN(v) ? "-" : Number(v).toFixed(d); }
function crHash(v) { return v ? esc(String(v).slice(0,12)) : "-"; }
function crSignalTime(v) {
  if (!v) return "-";
  const dt = new Date(v);
  if (Number.isNaN(dt.getTime())) return "-";
  const compact = x => x.toISOString().slice(0,16).replace("T", " ");
  const utc = compact(dt);
  const beijing = compact(new Date(dt.getTime() + 8*60*60*1000));
  return `${utc} UTC / ${beijing} 北京`;
}
function crBadge(state) {
  const item = CR_STATE[state] || [state || "未知", "#8b949e"];
  return `<span class="badge" style="color:${item[1]};border-color:${item[1]}">${esc(item[0])}</span>`;
}
const CR_MATURITY = {
  not_started: "尚未开始", pipeline_warmup: "管线预热(<48h)",
  collecting_no_starting_events: "采集中(尚无独立启动事件)", collecting: "采集中",
  preliminary_facts_only: "仅初步事实", formal_sample_ready: "达到正式样本门槛",
  preferred_sample_ready: "达到优选样本门槛",
};
const CR_PIPELINE = {
  healthy: ["健康", "#3fb950"], degraded: ["降级", "#d29922"],
  failed: ["故障", "#f85149"], not_started: ["未开始", "#8b949e"],
  unknown: ["未知", "#8b949e"],
};
function crForwardCell(item) {
  if (!item || item.status === "pending") return `<span style="color:var(--muted)">pending</span>`;
  if (item.status !== "mature" || item.net_return == null) return `<span class="neg">${esc(item.status||"缺数据")}</span>`;
  return `<span class="${cls(item.net_return)}">${crPct(item.net_return)}</span>`;
}
const CR_DECISION = {
  inconclusive_not_ready: ["未达到正式门槛", "#d29922"],
  inconclusive_data_quality: ["数据质量阻塞", "#f85149"],
  pass: ["正式检验通过", "#3fb950"],
  reject_not_demonstrated: ["未证明有效（拒绝）", "#f85149"],
};
const CR_GATE_LABEL = {
  calendar_days: "日历日不足", starting_episode_starts: "独立starting事件不足",
  mature_primary_outcomes: "T+24成熟starting结果不足", primary_signal_clusters: "独立信号时点不足",
  artifact_count_consistent: "制品数量未闭合", overdue_pending: "存在逾期未结算",
  primary_outcome_coverage: "T+24覆盖率不足", primary_missing_rate: "T+24缺失率过高",
};
async function loadCryptoRadarAnalysis() {
  const cards = $("#cr-analysis-cards"), statusBox = $("#cr-analysis-status"), meta = $("#cr-analysis-meta");
  try {
    const d = await api("/api/crypto-radar-forward-analysis");
    const ready = d.readiness || {}, req = ready.requirements || {}, primary = d.primary_protocol || {};
    const decision = CR_DECISION[d.decision] || [d.decision||"未知", "#8b949e"];
    const coverage = ready.primary_outcome_coverage;
    cards.innerHTML = [
      ["正式判定", decision[0], decision[1]],
      ["主检验", `starting · T+${primary.horizon_hours||24}h`, ""],
      ["日历日", `${ready.calendar_days||0}/${req.min_calendar_days||30}`, ""],
      ["独立starting事件", `${ready.starting_episode_starts||0}/${req.min_starting_episode_starts||30}`, ""],
      ["成熟主结果", `${ready.mature_primary_outcomes||0}/${req.min_mature_primary_outcomes||30}`, ""],
      ["独立时点", `${ready.primary_signal_clusters||0}/${req.min_primary_signal_clusters||20}`, ""],
      ["主结果覆盖率", coverage==null?"-":`${(Number(coverage)*100).toFixed(1)}% / ${(Number(req.min_primary_outcome_coverage||0.9)*100).toFixed(0)}%`, ""],
    ].map(x=>`<div class="card"><div class="label">${esc(x[0])}</div><div class="value" style="color:${x[2]||"var(--text)"};font-size:16px">${esc(x[1])}</div></div>`).join("");
    const gates = [...(ready.unmet_sample_gates||[]), ...(ready.data_quality_blockers||[])];
    const notices = [...(d.errors||[]).map(x=>`错误: ${x}`), ...(d.warnings||[]).map(x=>`警告: ${x}`)];
    if (d.primary_result == null) {
      notices.push(`门槛前不展示收益检验值；尚缺：${gates.map(x=>CR_GATE_LABEL[x]||x).join("、")||"等待最新制品同步"}`);
    } else {
      const result = d.primary_result;
      notices.push(`T+24相对BTC聚类均值 ${crPct(result.cluster_mean_relative_btc_return)} · 单侧95%下界 ${crPct(result.lower_confidence_bound)} · 成本后净收益 ${crPct(result.cluster_mean_net_return)}`);
    }
    statusBox.innerHTML = `<div class="panel" style="border-color:${decision[1]};color:${decision[1]}">${notices.map(esc).join("<br>")}</div>`;
    const disclosure = d.evidence_disclosure || {};
    meta.innerHTML = `<b>预注册证据</b> · protocol ${crHash(d.analysis_protocol_sha256)} · locked ${esc(crSignalTime(d.locked_at))} · source forward ${crHash(d.source_forward_config_sha256)}<br>
      主检验固定为 starting episode start 的 T+24 相对BTC，按 signal timestamp 聚类；watch不计入正式门槛。锁定前已见 starting=${esc(disclosure.starting_events_observed_before_lock||0)}、watch T+1=${esc(disclosure.watch_t1_outcomes_observed_before_lock||0)}；
      T+1/T+4/T+72仅做 Holm 校正诊断，不能用于 champion 晋级。`;
  } catch (e) {
    cards.innerHTML = "";
    statusBox.innerHTML = `<div class="empty neg">统计判定协议读取失败：${esc(e.message)}</div>`;
    meta.innerHTML = "";
  }
}
const CR_LAB_ACTION = {
  schema_validation: "协议/Schema校验",
  synthetic_fixture: "合成数据夹具",
  dry_run: "无数据dry-run",
  historical_forward_experiment: "冻结历史前向实验",
};
const CR_LAB_BLOCKER = {
  analysis_readiness: "S5.2尚未正式就绪",
  analysis_protocol_binding: "统计协议绑定不一致",
  analysis_artifact_missing: "缺少已验证统计制品",
  forward_summary_binding: "前向汇总绑定缺失或不一致",
  calendar_days: "日历日不足",
  starting_episode_starts: "独立starting事件不足",
  mature_primary_outcomes: "成熟T+24 starting结果不足",
  primary_signal_clusters: "独立信号时点不足",
  artifact_count_consistent: "制品数量未闭合",
  overdue_pending: "存在逾期未结算",
  primary_outcome_coverage: "主结果覆盖率不足",
  primary_missing_rate: "主结果缺失率过高",
  registry_tamper_or_corruption: "实验登记制品损坏或被篡改",
  synthetic_executor_invalid: "合成执行器协议或日志损坏",
};
function crLabBlocker(value) {
  if (String(value).startsWith("analysis_status:")) {
    return `S5.2状态不是ready（${String(value).split(":")[1]}）`;
  }
  return CR_LAB_BLOCKER[value] || value;
}
async function loadCryptoExperimentLab() {
  const cards = $("#cr-lab-cards"), statusBox = $("#cr-lab-status"), meta = $("#cr-lab-meta");
  try {
    const d = await api("/api/crypto-experiment-lab");
    const ready = d.readiness || {}, req = ready.requirements || {}, registry = d.registry || {};
    const executor = d.executor || {}, logs = executor.execution_logs || {}, budget = executor.resource_budget || {};
    const realAllowed = d.real_data_experiments_allowed === true;
    const executorReady = executor.status === "ready_synthetic_only";
    cards.innerHTML = [
      ["实验室状态", realAllowed ? "真实实验闸门已开" : "结构层已锁定", realAllowed ? "#3fb950" : "#d29922"],
      ["真实数据实验", realAllowed ? "允许（仍禁止晋级）" : "禁止", realAllowed ? "#3fb950" : "#f85149"],
      ["日历日", `${ready.calendar_days||0}/${req.min_calendar_days||30}`, ""],
      ["独立starting", `${ready.starting_episode_starts||0}/${req.min_starting_episode_starts||30}`, ""],
      ["成熟T+24", `${ready.mature_primary_outcomes||0}/${req.min_mature_primary_outcomes||30}`, ""],
      ["独立时点", `${ready.primary_signal_clusters||0}/${req.min_primary_signal_clusters||20}`, ""],
      ["已登记spec/result", `${registry.specs||0}/${registry.results||0}`, (registry.invalid_artifacts||0)>0 ? "#f85149" : ""],
      ["合成执行器", executorReady ? "已就绪（仅合成）" : "无效/锁定", executorReady ? "#3fb950" : "#f85149"],
      ["执行成功/失败", `${logs.succeeded||0}/${logs.failed||0}`, (logs.invalid_artifacts||0)>0 ? "#f85149" : ""],
    ].map(x=>`<div class="card"><div class="label">${esc(x[0])}</div><div class="value" style="color:${x[2]||"var(--text)"};font-size:16px">${esc(x[1])}</div></div>`).join("");
    const allowed = (d.allowed_actions||[]).map(x=>CR_LAB_ACTION[x]||x);
    const blockers = (d.blockers||[]).map(crLabBlocker);
    const errors = (d.errors||[]).map(x=>`错误: ${x}`);
    const lines = [
      `当前允许：${allowed.join("、")||"无"}`,
      realAllowed ? "正式样本闸门已满足，但结果仍只能形成研究证据，不能自动晋级。" : `真实历史参数实验仍被拒绝：${blockers.join("、")||"等待验证制品"}`,
      executorReady ? "合成执行器已就绪：只接受内存 JSON 夹具；页面没有运行按钮。" : "合成执行器失败关闭，不能执行任何实验。",
      ...errors,
    ];
    statusBox.innerHTML = `<div class="panel" style="border-color:${errors.length?"#f85149":realAllowed?"#3fb950":"#d29922"};color:${errors.length?"#f85149":realAllowed?"#3fb950":"#d29922"}">${lines.map(esc).join("<br>")}</div>`;
    const contract = d.statistical_contract || {}, cost = contract.cost_model || {}, spec = d.specification_contract || {};
    meta.innerHTML = `<b>不可变实验治理</b> · lab ${crHash(d.lab_protocol_sha256)} · source analysis ${crHash(d.source_analysis_protocol_sha256)} · locked ${esc(crSignalTime(d.locked_at))}<br>
      每份实验必须先冻结单一假设、单一候选与单一变更字段；主指标 ${esc(contract.primary_endpoint||"-")}，基准 ${esc(contract.benchmark||"-")}，按 ${esc(contract.independent_unit||"-")} 聚类，固定成本 ${esc(cost.round_trip_bps??"-")} bps。<br>
      <b>合成执行预算</b> · executor ${crHash(executor.executor_protocol_sha256)} · rows≤${esc(budget.max_fixture_rows??"-")} · payload≤${esc(budget.max_payload_bytes??"-")} bytes · ops≤${esc(budget.max_operations??"-")} · wall≤${esc(budget.max_wall_time_ms??"-")} ms。<br>
      pre-maturity modes=${esc((spec.pre_maturity_allowed_modes||[]).join(", "))}；任何结果均不能自动生成candidate/champion、消费holdout、启用OKX Demo、读取账户或下单。`;
  } catch (e) {
    cards.innerHTML = "";
    statusBox.innerHTML = `<div class="empty neg">受控实验室状态读取失败：${esc(e.message)}</div>`;
    meta.innerHTML = "";
  }
}
async function loadCryptoRadarForward() {
  const summary = $("#cr-forward-summary"), recent = $("#cr-forward-recent");
  try {
    const d = await api("/api/crypto-radar-forward");
    const ledger = d.ledger || {}, outcomes = d.outcomes || {}, maturity = d.maturity || {};
    const reliability = d.reliability || {}, pipe = CR_PIPELINE[reliability.status] || [reliability.status||"未知", "#8b949e"];
    const gates = maturity.gates || {}, requirements = maturity.requirements || {};
    $("#cr-forward-cards").innerHTML = [
      ["成熟状态", CR_MATURITY[maturity.status] || maturity.status || "-", gates.formal?"#3fb950":"#d29922"],
      ["管线健康", pipe[0], pipe[1]],
      ["信号时点", String(ledger.signal_time_clusters||0), ""],
      ["日历日", `${ledger.calendar_days||0}/${requirements.formal_min_calendar_days||30}`, ""],
      ["独立启动事件", `${ledger.starting_episode_starts||0}/${requirements.formal_min_starting_episodes||30}`, ""],
      ["已到期结果", String(outcomes.mature||0), "#3fb950"],
      ["待到期", String(outcomes.pending||0), ""],
      ["缺数据", String(outcomes.missing_data||0), (outcomes.missing_data||0)>0?"#d29922":""],
      ["逾期未结算", String(reliability.overdue_pending||0), (reliability.overdue_pending||0)>0?"#f85149":"#3fb950"],
      ["固定往返成本", `${crNum((d.cost_model||{}).round_trip_bps,0)} bps`, ""],
    ].map(x=>`<div class="card"><div class="label">${esc(x[0])}</div><div class="value" style="color:${x[2]||"var(--text)"};font-size:17px">${esc(x[1])}</div></div>`).join("");
    const crAlerts = reliability.alerts||[];
    const crSevLabel = x => x.severity==="error" ? "错误" : x.severity==="info" ? "提示" : "警告";
    const pipelineAlerts = crAlerts.map(x=>`${crSevLabel(x)}: ${x.message||x.code}${x.count>1?` (${x.count})`:""}`);
    const notices = [...(d.errors||[]).map(x=>`错误: ${x}`), ...(d.warnings||[]), ...pipelineAlerts];
    const hasPipelineError = crAlerts.some(x=>x.severity==="error");
    // info 只是事实披露（例如合约已下架），不能把面板染成告警色，否则"不降级"这件事在页面上看不出来。
    const hasNonInfo = hasPipelineError || crAlerts.some(x=>x.severity!=="info")
      || (d.errors||[]).length>0 || (d.warnings||[]).length>0;
    const crNoticeColor = hasPipelineError ? "#f85149" : hasNonInfo ? "#d29922" : "var(--muted)";
    $("#cr-forward-warnings").innerHTML = notices.length
      ? `<div class="panel" style="border-color:${crNoticeColor};color:${crNoticeColor}">${notices.map(esc).join("<br>")}</div>` : "";
    const horizons = d.horizons_hours || [];
    if (!horizons.length) {
      summary.innerHTML = `<div class="empty">尚无前向协议数据</div>`;
    } else {
      summary.innerHTML = `<table><tr><th>期限</th><th>成熟/待定</th><th>启动样本</th><th>全部净收益均值</th><th>相对BTC</th><th>MFE</th><th>MAE</th><th>时点聚类</th><th>缺数据</th></tr>` +
        horizons.map(h=>{
          const item = (d.per_horizon||{})[String(h)] || {}, all = item.all || {}, starting = item.starting || {};
          return `<tr><td>T+${esc(h)}h</td><td>${esc(all.n||0)} / ${esc(item.pending||0)}</td><td>${esc(starting.n||0)}</td>
            <td class="${cls(all.mean_net_return)}">${crPct(all.mean_net_return)}</td><td class="${cls(all.mean_relative_btc_return)}">${crPct(all.mean_relative_btc_return)}</td>
            <td>${crPct(all.mean_mfe)}</td><td>${crPct(all.mean_mae)}</td><td>${esc(all.signal_time_clusters||0)}</td><td>${esc(item.missing_data||0)}</td></tr>`;
        }).join("") + `</table>`;
    }
    const events = d.recent_events || [];
    if (!events.length) {
      recent.innerHTML = `<div class="empty">尚无前向事件；下一次整点雷达运行会自动建立不可变事件台账。</div>`;
    } else {
      recent.innerHTML = `<table><tr><th>信号时间</th><th class="left">币种</th><th>状态</th><th>得分</th>${horizons.map(h=>`<th>T+${esc(h)}h</th>`).join("")}</tr>` +
        events.map(event=>`<tr><td>${esc(crSignalTime(event.signal_close))}</td><td class="left">${esc(event.symbol)}</td><td>${crBadge(event.state)}</td><td>${crNum(event.score,1)}</td>
          ${horizons.map(h=>`<td>${crForwardCell((event.horizons||{})[String(h)])}</td>`).join("")}</tr>`).join("") + `</table>`;
    }
    const sources = d.source_reports || {};
    $("#cr-forward-meta").innerHTML = `<b>前向证据链</b> · protocol ${esc(d.protocol_version||"-")} · config ${crHash(d.forward_config_sha256)} · summary ${crHash(d.summary_sha256)}<br>
      事件制品 ${esc(ledger.events||0)}（watch ${esc(ledger.watch_events||0)} / starting ${esc(ledger.starting_events||0)}） ·
      正式源报告 ${esc(sources.matched_frozen_config||0)}/${esc(sources.verified_total||0)}（忽略其他试验配置 ${esc(sources.ignored_other_config||0)}） ·
      上游信号年龄 ${reliability.source_signal_age_hours==null?"-":esc(crNum(reliability.source_signal_age_hours,1))+"h"} · 结果闭合 ${esc(reliability.accounted_outcomes||0)}/${esc(reliability.expected_outcomes||0)} ·
      同一信号时点按聚类统计，不把多个币当作完全独立样本；当前 alpha_validated=false，结论为空。`;
  } catch (e) {
    summary.innerHTML = `<div class="empty neg">前向追踪读取失败：${esc(e.message)}</div>`;
    recent.innerHTML = "";
  }
  await loadCryptoRadarAnalysis();
  await loadCryptoExperimentLab();
}
async function loadCryptoRadar() {
  const table = $("#cr-table");
  try {
    const d = await api("/api/crypto-radar");
    const status = CR_STATUS[d.status] || [d.status || "未知", "#8b949e"];
    const cov = d.coverage || {};
    const budget = d.request_budget || {};
    $("#cr-cards").innerHTML = [
      ["雷达状态", status[0], status[1]],
      ["信号截止", crSignalTime(d.signal_bar_close), ""],
      ["OHLCV覆盖", `${cov.ohlcv_usable||0}/${cov.selected_symbols||0}`, cov.complete_ratio===1?"#3fb950":"#d29922"],
      ["公开请求预算", `${budget.used||0}/${budget.limit||0}`, (budget.failed_calls||0)>0?"#d29922":""],
      ["启动中", String((d.rows||[]).filter(r=>r.state==="starting").length), "#3fb950"],
      ["报告年龄", d.age_minutes==null?"-":`${crNum(d.age_minutes,0)}分钟`, d.status==="stale"?"#d29922":""],
    ].map(x=>`<div class="card"><div class="label">${esc(x[0])}</div><div class="value" style="color:${x[2]||"var(--text)"}">${esc(x[1])}</div></div>`).join("");
    const notices = [...(d.errors||[]).map(x=>`错误: ${x}`), ...(d.warnings||[])];
    $("#cr-warnings").innerHTML = notices.length
      ? `<div class="panel" style="border-color:${(d.errors||[]).length?"#f85149":"#d29922"};color:${(d.errors||[]).length?"#f85149":"#d29922"}">${notices.map(esc).join("<br>")}</div>`
      : "";
    const rows = d.rows || [];
    if (!rows.length) {
      table.innerHTML = `<div class="empty">${d.status==="absent"?"尚无雷达报告；可到「系统 → 任务中心」运行 Crypto启动雷达。":"本期没有可展示币种；空结果不会触发放宽阈值。"}</div>`;
    } else {
      table.innerHTML = `<table><tr><th>排名</th><th class="left">币种</th><th>状态</th><th>得分</th><th>1h</th><th>4h</th><th>24h</th><th>相对BTC</th><th>量比</th><th>突破</th><th>波动释放</th><th>资金费</th><th>价差bps</th><th class="left">降级/否决</th></tr>` +
        rows.map(r=>`<tr>
          <td>${esc(r.rank??"-")}</td>
          <td class="left"><a href="#" data-radar-symbol="${esc(r.symbol)}" style="color:var(--blue);text-decoration:none">${esc(r.symbol)}</a></td>
          <td>${crBadge(r.state)}</td><td>${r.score==null?"-":crNum(r.score,1)}</td>
          <td class="${cls(r.return_1h)}">${crPct(r.return_1h)}</td><td class="${cls(r.return_4h)}">${crPct(r.return_4h)}</td>
          <td class="${cls(r.return_24h)}">${crPct(r.return_24h)}</td><td class="${cls(r.relative_btc_24h)}">${crPct(r.relative_btc_24h)}</td>
          <td>${r.volume_ratio==null?"-":crNum(r.volume_ratio,2)+"x"}</td><td>${crPct(r.breakout_pct)}</td>
          <td>${r.volatility_release==null?"-":crNum(r.volatility_release,2)+"x"}</td><td>${crPct(r.funding_rate)}</td>
          <td>${crNum(r.spread_bps,1)}</td><td class="left" style="color:var(--muted);font-size:11px">${[...(r.reasons||[]),...(r.warnings||[])].map(esc).join(" · ")||"-"}</td>
        </tr>`).join("") + `</table>`;
      table.querySelectorAll("[data-radar-symbol]").forEach(link=>link.addEventListener("click", e=>{
        e.preventDefault(); gotoChart(link.dataset.radarSymbol, "crypto");
      }));
    }
    $("#cr-meta").innerHTML = `
      <b>可审计输入</b> · code ${crHash(d.code_commit)} · rules ${crHash(d.scoring_code_sha256)} · config ${crHash(d.config_sha256)} · universe ${crHash(d.universe_sha256)} · report ${crHash(d.report_sha256)}<br>
      funding覆盖 ${esc(cov.funding_available||0)}/${esc(cov.selected_symbols||0)} · OI覆盖 ${esc(cov.open_interest_available||0)}/${esc(cov.selected_symbols||0)} ·
      规则固定为 v1，页面不能修改阈值；starting/watch 只会在后续前向追踪中验证，不会自动晋级策略或获得交易权限。`;
    await loadCryptoRadarForward();
  } catch (e) {
    table.innerHTML = `<div class="empty neg">雷达读取失败：${esc(e.message)}</div>`;
    await loadCryptoRadarForward();
  }
}
$("#cr-refresh").addEventListener("click", loadCryptoRadar);
loaders["crypto-radar"] = loadCryptoRadar;
