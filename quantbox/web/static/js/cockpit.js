// 后端契约字段缺失 与 "确实没有交集" 必须可区分: 前者是 bug, 后者是正常状态。
// 缺失时保持保守语义(validated 永远 false, 绝不宣称高置信度), 但额外挂上
// contract_missing, 由 cockpitContractWarning() 显式报出来 —— 而不是伪装成一个
// 看起来正常的 no_screen, 让人误以为"今天就是没有交集"。
// 后端侧同一字段已由 quantbox/web/smoke.py 守卫; 这里补的是页面侧可见性。
function cockpitContract(obj, key, conservative) {
  if (obj && Object.prototype.hasOwnProperty.call(obj, key) && obj[key]) {
    return obj[key];
  }
  return Object.assign({}, conservative, {contract_missing: key});
}

// 汇总本次渲染缺失的契约字段, 供页面顶部提示。
function cockpitContractWarning() {
  const missing = Array.from(arguments)
    .filter(o => o && o.contract_missing)
    .map(o => o.contract_missing);
  if (!missing.length) return '';
  const uniq = Array.from(new Set(missing));
  return '<div class="empty" style="color:var(--red);border:1px solid var(--red);'
    + 'border-radius:6px;padding:6px 10px;margin-bottom:8px;font-size:12px">'
    + '<b>接口契约异常</b> · 后端未返回字段: ' + uniq.map(esc).join('、')
    + ' —— 这不是"今天没有交集", 而是 /api/dashboard-summary 的返回结构变了。'
    + '请查后端(<code>qeval smoke</code> 会复现), 不要当成正常状态。</div>';
}

/* ---------- 决策驾驶舱 ---------- */
let cpData = null, cpTrack = "smart";
document.getElementById("cp-track-sel").onchange = e => { cpTrack = e.target.value; renderCockpitTop5(); };
async function loadCockpit() {
  try {
    cpData = await api("/api/dashboard-summary");
  } catch (e) { cpData = null; }
  renderCockpit();
  loadObservationCard();
  loadTrackOutcomesCard();
}

const OBS_RUN_STATUS = {
  ok: ["已发布", "#3fb950"], already_present: ["幂等(已存在)", "#3fb950"],
  skipped_non_trading_day: ["非交易日跳过", "#8b949e"], absent: ["尚无运行", "#8b949e"],
  failed: ["失败", "#f85149"], unknown: ["未知", "#8b949e"],
};

async function loadObservationCard() {
  const host = $("#cp-observation");
  if (!host) return;
  try {
    const d = await api("/api/ashare-observation");
    const run = d.run || {}; const obs = d.latest_observation || {};
    const badge = OBS_RUN_STATUS[run.status] || [run.status || "未知", "#8b949e"];
    const cfgShort = obs.config_sha256 ? String(obs.config_sha256).slice(0, 12) : "-";
    const pitShort = obs.pit_sha256 ? String(obs.pit_sha256).slice(0, 12) : "-";
    const evShort = obs.event_sha256 ? String(obs.event_sha256).slice(0, 12) : "-";
    const warns = (obs.data_warnings || []).length
      ? `<div style="margin-top:6px;color:var(--amber);font-size:12px">数据降级：${(obs.data_warnings || []).map(esc).join("；")}</div>`
      : "";
    const reason = run.reason ? `<div style="margin-top:6px;color:var(--muted);font-size:12px">原因：${esc(run.reason)}</div>` : "";
    const errs = (d.errors || []).length
      ? `<div style="margin-top:6px;color:var(--red);font-size:12px">${(d.errors || []).map(esc).join("<br>")}</div>` : "";
    const rows = [
      ["观察配置", esc(obs.config_version || "固定观察 v1")],
      ["报告日期", esc(obs.report_date || run.report_date || "-")],
      ["config hash", `<code>${esc(cfgShort)}</code>`],
      ["PIT hash", `<code>${esc(pitShort)}</code>`],
      ["事件 hash", `<code>${esc(evShort)}</code>`],
      ["入选数", obs.n_picks == null ? "-" : Number(obs.n_picks)],
      ["最近运行", esc(run.started_at || "-")],
    ];
    host.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:6px">
        <b>固定配置观察（观察，不构成交易建议）</b>
        <span class="badge" style="color:${badge[1]};border:1px solid ${badge[1]};background:transparent">${esc(badge[0])}</span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:6px;font-size:12px;color:var(--muted)">
        ${rows.map(([l, v]) => `<div>${esc(l)}：${v}</div>`).join("")}
      </div>${warns}${reason}${errs}`;
  } catch (e) {
    host.innerHTML = `<div class="empty" style="color:var(--red)">观察状态查询失败：${esc(e.message)}</div>`;
  }
}
async function loadTrackOutcomesCard() {
  const host = $("#cp-track-outcomes");
  if (!host) return;
  try {
    const d = await api("/api/ashare-track-outcomes");
    const oc = d.outcomes || {};
    const byTrack = d.by_track || {};
    const run = d.run || {};
    const asOf = d.evaluation_as_of ? `<span style="color:var(--muted)">as_of ${esc(d.evaluation_as_of)}</span>` : "";
    const incon = d.inconclusive_small_sample
      ? `<div style="margin-top:6px;font-size:11px;color:#d29922">样本不足(&lt;5), 不下"有效/无效"结论</div>` : "";
    // outcome 状态摘要: matured/pending/failed 计数
    const statLine = `已到期 ${oc.matured||0} / 未到期 ${oc.pending_only||0} / 失败 ${oc.failed||0} (共 ${oc.total||0})`;
    // 按 track 的覆盖率(取 T+5/T+20 都有的 track)
    const trackRows = Object.entries(byTrack).filter(([_,s]) => (s.n_dates||0) > 0).map(([t,s]) => {
      const cov = s.fill_coverage!=null ? (s.fill_coverage*100).toFixed(0)+'%' : '-';
      const wr5 = s.win_rate_5!=null ? (s.win_rate_5*100).toFixed(0)+'%' : '<span style="color:var(--muted)">-</span>';
      const wr20 = s.win_rate_20!=null ? (s.win_rate_20*100).toFixed(0)+'%' : '<span style="color:var(--muted)">-</span>';
      return `<tr><td class="left">${esc(t)}</td><td>${s.n_dates||0}</td><td>${cov}</td>
        <td>${wr5}<span style="color:var(--muted);font-size:10px"> (n=${s.n_periods_5||0})</span></td>
        <td>${wr20}<span style="color:var(--muted);font-size:10px"> (n=${s.n_periods_20||0})</span></td></tr>`;
    }).join("");
    const trackTable = trackRows
      ? `<table style="font-size:11px;margin-top:6px"><tr>
        <th class="left">榜单</th><th>期数</th><th>成交覆盖</th><th>T+5胜率</th><th>T+20胜率</th></tr>${trackRows}</table>`
      : `<div class="empty" style="font-size:11px">尚未建立追踪记录</div>`;
    const latest = (d.latest_outcomes || []).slice(0, 3);
    const pendingRows = latest.map(o => {
      const hs = o.horizons || {}; const due = o.due_dates || {};
      const mtm = ((o.per_track_summary || {}).smart || {}).mark_to_market || {};
      const fmt = n => hs[String(n)] === "matured"
        ? `<span style="color:var(--green)">已到期</span>`
        : `<span style="color:var(--muted)">${esc(due[String(n)] || "待定")} 待结算</span>`;
      const pct = v => v == null ? "-" : `${v >= 0 ? "+" : ""}${(Number(v)*100).toFixed(2)}%`;
      let mark = `<span style="color:var(--muted)">暂无</span>`;
      if (mtm.status === "pending_entry") {
        mark = `<span style="color:var(--muted)">待次日开盘</span>`;
      } else if (["available", "partial"].includes(mtm.status)) {
        const color = Number(mtm.excess_return) >= 0 ? "var(--green)" : "var(--red)";
        mark = `<div style="color:${color}">净 ${pct(mtm.net_return)} / 超额 ${pct(mtm.excess_return)}</div>
          <div style="font-size:10px;color:var(--muted)">平均单股MAE ${pct(mtm.avg_symbol_max_adverse_return)} · 覆盖 ${mtm.n_marked||0}/${mtm.n_entered||0}</div>`;
      }
      return `<tr><td class="left">${esc(o.signal_date || "-")}</td><td>${esc(o.entry_day || "-")}</td><td>${mark}</td><td>${fmt(5)}</td><td>${fmt(20)}</td></tr>`;
    }).join("");
    const pendingTable = pendingRows
      ? `<table style="font-size:11px;margin-top:6px"><tr><th class="left">观察日</th><th>次日开盘</th><th>观察中盯市</th><th>T+5</th><th>T+20</th></tr>${pendingRows}</table>`
      : "";
    const runBad = ["failed", "partial_failure"].includes(run.status);
    const runLine = `<div style="font-size:11px;color:${runBad ? "var(--red)" : "var(--muted)"};margin-top:4px">最近自动追踪：${esc(run.status || "absent")} · ${esc(run.ended_at || "尚未运行")}${run.reason ? ` · ${esc(run.reason)}` : ""}</div>`;
    host.innerHTML = `
      <div style="font-size:11px;color:var(--muted);margin-top:4px">${statLine} ${asOf}</div>
      ${runLine}${pendingTable}${trackTable}${incon}
      <div style="font-size:10px;color:#d29922;margin-top:4px">观察中盯市仅供诊断，不计入独立样本，不参与策略晋级</div>
      <div style="font-size:10px;color:var(--muted);margin-top:4px">追踪结果，不构成交易建议</div>`;
  } catch (e) {
    host.innerHTML = `<div class="empty" style="color:var(--red);font-size:11px">追踪状态查询失败：${esc(e.message)}</div>`;
  }
}
function renderCockpit() {
  if (!cpData) {
    $("#cp-intersection").innerHTML = `<div class="empty">数据加载失败</div>`;
    $("#cp-top5").innerHTML = ""; $("#cp-track-recent").innerHTML = "";
    return;
  }
  // 日期过旧提醒
  if (cpData.screen_stale) {
    $("#cp-stale").style.display = "block";
    $("#cp-stale").textContent = `⚠ 选股报告日期 ${cpData.screen_date || "未知"} 已过时, 建议重跑 screen`;
  } else { $("#cp-stale").style.display = "none"; }
  // 只有有效ML冠军的交集才允许称为高置信度；未验证模型仅展示研究观察。
  const interStatus = cockpitContract(cpData, "intersection_status", {state:"no_screen", validated:false, reason:"暂无可用交集"});
  const mlStatus = cockpitContract(cpData, "ml_status", {state:"no_screen", validated:false});
  const isValidated = interStatus.validated === true && mlStatus.state === "champion";
  const isResearch = interStatus.state === "unvalidated";
  $("#cp-contract-warn").innerHTML = cockpitContractWarning(interStatus, mlStatus);
  $("#cp-intersection-title").textContent = isValidated
    ? "今日高置信度标的（聪明钱榜 ∩ 有效ML冠军榜）"
    : (isResearch ? "未验证研究交集（不是交易建议）" : "交集状态（聪明钱榜 ∩ ML排序榜）");

  // 经验证交集可叠加 regime 置信度；研究交集不做置信度升级。
  const rgState = cpData.regime && cpData.regime.state;
  let regTag = "", regNote = "", regBadgeCls = "b-ok";
  if (isValidated && rgState === "risk_off") {
    regTag = "⚠ 大盘risk_off降权"; regNote = "大盘弱势, 交集信号置信度下调, 建议轻仓或观望"; regBadgeCls = "b-bad";
  } else if (isValidated && rgState === "neutral") {
    regTag = "◐ 大盘neutral谨慎"; regNote = "大盘震荡, 交集信号正常但需控制仓位"; regBadgeCls = "b-wait";
  } else if (isValidated && rgState === "risk_on") {
    regTag = "✓ 大盘risk_on加持"; regNote = "大盘强势, 交集信号置信度最高"; regBadgeCls = "b-ok";
  }
  const inter = isResearch ? (cpData.research_intersection || []) : (cpData.intersection || []);
  if (!inter.length) {
    $("#cp-intersection").innerHTML = `<div class="empty">${esc(interStatus.reason || "暂无可用交集")}</div>`;
  } else {
    const researchNote = isResearch
      ? `<div style="margin-bottom:10px;padding:6px 10px;border-radius:6px;background:var(--card-bg);border:1px solid #d29922;font-size:12px;color:#d29922"><b>⚠ 未验证</b> · ${esc(interStatus.reason || "仅供研究观察")}</div>`
      : "";
    const regimeNote = regTag ? `<div style="margin-bottom:10px;padding:6px 10px;border-radius:6px;background:var(--card-bg);border:1px solid var(--border);font-size:12px;color:var(--muted)"><b>${regTag}</b> · ${regNote}</div>` : "";
    const header = researchNote || regimeNote;
    $("#cp-intersection").innerHTML = header + `<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px">` +
      inter.map(s => {
        // risk_off 时在 action badge 旁加降权标记
        const downMark = isValidated && rgState === "risk_off" ? ` <span class="badge b-bad" style="font-size:10px">降权</span>` : (isValidated && rgState === "risk_on" ? ` <span class="badge b-ok" style="font-size:10px">加持</span>` : "");
        return `
        <div class="card" style="cursor:pointer" onclick="gotoChart('${esc(s.symbol)}','ashare')">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <b>${esc(s.name)} <span style="color:var(--muted);font-size:12px">${esc(s.symbol)}</span></b>
            <span><span class="badge ${ACT_CLS[s.action]||'b-wait'}" title="${esc(s.action_note||'')}">${esc(s.action||'-')}</span>${downMark}</span>
          </div>
          <div style="margin:6px 0">现价 ${fmt(s.close)} · 事件分 <b class="${cls(s.event_score)}">${s.event_score>0?'+':''}${s.event_score||0}</b> · ML分 ${s.ml_score!=null?fmt(s.ml_score,3):'-'}${s.suggested_pos!=null?` · 建议仓位 <b style="color:var(--blue)">${(+s.suggested_pos).toFixed(1)}%</b>`:''}</div>
          <div style="color:var(--muted);font-size:12px">${esc(s.detail||'')}<br><span style="color:var(--blue);font-size:11px">点击查看K线 -></span></div>
        </div>`;
      }).join("") + `</div>`;
  }
  renderCockpitTop5();
  // B4: 大盘 regime 红绿灯
  const rg = cpData.regime;
  const rgColors = {risk_on:"#3fb950", risk_off:"#f85149", neutral:"#d29922"};
  if (rg && rg.state && rg.state !== "unknown") {
    const col = rgColors[rg.state] || "var(--muted)";
    $("#cp-regime").innerHTML = `
      <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px">
        <span style="font-size:20px;color:${col}">●</span>
        <b style="color:${col};font-size:16px">${esc(rg.state)}</b>
        <span style="color:var(--muted)">${esc(rg.advice||"")}</span>
      </div>
      <div style="font-size:13px;color:var(--muted)">
        沪深300偏离MA200: <b style="color:${col}">${(rg.close_vs_ma200*100).toFixed(2)}%</b> ·
        波动率分位: <b>${(rg.vol_pct*100).toFixed(0)}%</b> ·
        20日年化波动: ${((rg.vol20_annualized||0)*100).toFixed(1)}%
      </div>`;
  } else {
    $("#cp-regime").innerHTML = `<div class="empty">暂无 regime 数据(重跑 screen 或指数数据不足)</div>`;
  }
  // 榜单追踪最近 3 期
  const tr = cpData.track_recent || [];
  if (!tr.length) {
    $("#cp-track-recent").innerHTML = `<div class="empty">暂无追踪数据(任务中心跑"榜单追踪")</div>`;
  } else {
    $("#cp-track-recent").innerHTML = `<table style="font-size:12px"><tr>
      <th class="left">日期</th><th class="left">榜单</th><th>n</th><th>T+5超额</th><th>T+20超额</th></tr>` +
      tr.map(p => `<tr>
        <td class="left">${esc(p.date)}</td><td class="left">${esc(p.track)}</td><td>${p.n||0}</td>
        <td class="${cls(p.exc5)}">${p.exc5!=null?pct(p.exc5):'-'}</td>
        <td class="${cls(p.exc20)}">${p.exc20!=null?pct(p.exc20):'-'}</td>
      </tr>`).join("") + `</table>`;
  }
}
function renderCockpitTop5() {
  if (!cpData || !cpData.top5) { $("#cp-top5").innerHTML = ""; return; }
  const rows = (cpData.top5[cpTrack] || []);
  const mlStatus = cockpitContract(cpData, "ml_status", {state:"no_screen", validated:false});
  const statusReason = (cpData.intersection_status || {}).reason || "";
  const mlNotice = cpTrack === "ml" && mlStatus.state !== "champion"
    ? `<div style="margin-bottom:10px;padding:6px 10px;border-radius:6px;background:var(--card-bg);border:1px solid #d29922;font-size:12px;color:#d29922"><b>⚠ ML榜未验证</b> · ${esc(statusReason || "仅供研究观察，不是交易建议")}</div>`
    : "";
  if (!rows.length) {
    const emptyReason = cpTrack === "ml" && statusReason ? statusReason : "该榜无数据";
    $("#cp-top5").innerHTML = mlNotice + `<div class="empty">${esc(emptyReason)}</div>`;
    return;
  }
  const labels = {smart:"得分", forecast:"幅度%", ml:"ML分", tech:"技术分"};
  $("#cp-top5").innerHTML = mlNotice + `<table style="font-size:13px"><tr>
    <th class="left">代码</th><th class="left">名称</th><th>现价</th><th>${labels[cpTrack]||'分'}</th></tr>` +
    rows.map(r => `<tr>
      <td class="left">${symCell(r.symbol, "ashare")}</td><td class="left">${esc(r.name)}</td>
      <td>${fmt(r.close)}</td><td><b>${r.score!=null?r.score:'-'}</b></td>
    </tr>`).join("") + `</table>`;
}
loaders.cockpit = loadCockpit;
