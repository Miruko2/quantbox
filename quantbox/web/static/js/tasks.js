/* ---------- 任务中心 ---------- */
/* D4: 任务日志改为 SSE 实时流(/api/task-stream/{kind}), 轮询降级为 fallback。
 *   - 选中一个任务后, 若该任务正在运行, 建立 EventSource 流式读取日志行
 *   - 流断开(任务结束/网络中断)后回退到 5 秒轮询补全
 *   - /api/tasks 列表本身仍用 5 秒轮询(只在有运行中任务时) */
let tkSelected = null, tkTimer = null, tkSSE = null;
const fmtDur = s => s == null ? "-" : s < 90 ? `${s}秒` : `${Math.round(s/60)}分钟`;
async function loadTasks() {
  const tasks = await api("/api/tasks");
  const startup = await api("/api/startup-data/check").catch(()=>null);
  const status = document.getElementById("tk-startup-status");
  if (status && startup) {
    const labels = (startup.due||[]).map(x=>x.label).join("、");
    const messages = {
      weekend: "周末不生成交易日快照",
      before_close: `等待收盘（${startup.after||"15:40"}后自动执行）`,
      non_trading_day: `今天非交易日（最近交易日 ${startup.market_date||"-"}）`,
      market_calendar_unavailable: "暂时无法确认交易日，可稍后手动重试",
      complete: "今日PIT与事件快照均已完成",
      due: labels ? `待执行：${labels}` : "准备执行",
      recovery_running: `正在补跑 ${startup.recovery?.target_date||"漏采日"} 收盘数据`,
      missed_trading_day: startup.recovery?.eligible
        ? `检测到 ${startup.recovery.target_date} 漏采；数据已就绪，可在${startup.recovery.cutoff}前安全补跑`
        : `检测到 ${startup.recovery?.target_date||"历史交易日"} 漏采；当前不可安全补跑（不会拿盘中行情冒充历史快照）`,
    };
    status.textContent = messages[startup.reason] || startup.reason || "-";
    status.className = startup.reason === "complete" ? "pos" :
      (["due", "missed_trading_day", "recovery_running"].includes(startup.reason) ? "warn" : "");
    const startupBtn = document.getElementById("tk-startup-run");
    if (startupBtn) {
      if (startup.recovery) {
        startupBtn.textContent = startup.reason === "recovery_running"
          ? "补跑中"
          : `补跑 ${startup.recovery.target_date}`;
        startupBtn.disabled = startup.reason === "recovery_running" || !startup.recovery.eligible;
      } else {
        startupBtn.textContent = "立即检查并运行";
        startupBtn.disabled = false;
      }
    }
  }
  const anyRunning = tasks.some(t => t.running) || Boolean((startup?.running||[]).length);
  $("#tk-cards").innerHTML = tasks.map(t => {
    let last = "尚未运行过";
    if (t.last) {
      let outcome = t.last.ok ? '<span class="pos">成功</span>' : '<span class="neg">失败</span>';
      if (t.last.status === "degraded_skipped") {
        outcome = `<span class="warn">降级（${Number(t.last.skipped)||0}项skip）</span>`;
      } else if (t.last.status === "runner_error") {
        outcome = '<span class="neg">运行器错误</span>';
      }
      last = `上次: ${esc(t.last.ended_at||"")} · ${outcome} · 耗时${fmtDur(t.last.duration_s)}`;
    }
    const status = t.running
      ? `<span class="pos">运行中 ${fmtDur(t.elapsed_s)} / 预计${fmtDur(t.est_s)}</span>`
      : `预计耗时 ${fmtDur(t.est_s)}`;
    const dataDate = t.latest_data_date
      ? `<div style="font-size:11px;margin-top:4px">最近完整数据日：<span class="pos">${esc(t.latest_data_date)}</span></div>`
      : "";
    return `<div class="card" style="cursor:pointer;${tkSelected===t.kind?'border-color:var(--blue);':''}" onclick="selectTask('${t.kind}')">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <b>${esc(t.label)}</b>
        <button class="btn" style="padding:5px 14px" onclick="event.stopPropagation();runTask('${t.kind}')" ${t.running?"disabled":""}>${t.running?"运行中":"运行"}</button>
      </div>
      <div style="color:var(--muted);font-size:12px;line-height:1.6;margin-bottom:8px">${esc(t.desc)}</div>
      <div style="font-size:12px;margin-bottom:4px">${status}</div>
      <div style="color:var(--muted);font-size:11px">${last}</div>
      ${dataDate}
      <div style="color:var(--muted);font-size:11px;margin-top:4px">${esc(t.hint)}</div>
    </div>`;
  }).join("");
  // 有任务运行时5秒轮询(刷新卡片状态; 日志走 SSE)
  if (anyRunning && !tkTimer) tkTimer = setInterval(() => { if (document.querySelector("#page-tasks.active")) refreshTaskView(); else { clearInterval(tkTimer); tkTimer = null; } }, 5000);
  if (!anyRunning && tkTimer) { clearInterval(tkTimer); tkTimer = null; }
  // D4: 若当前选中的任务在运行, 确保 SSE 流已建立
  if (tkSelected) ensureSSE(tasks.find(t => t.kind === tkSelected));
}
function ensureSSE(task) {
  if (!task || !task.running) {
    // 任务不在运行: 关闭 SSE, 留在当前日志
    if (tkSSE) { tkSSE.close(); tkSSE = null; }
    return;
  }
  if (tkSSE && tkSSE._kind === tkSelected) return;  // 流已在跑同一任务
  if (tkSSE) tkSSE.close();
  const es = new EventSource(`/api/task-stream/${encodeURIComponent(tkSelected)}`);
  es._kind = tkSelected;
  es.onmessage = ev => {
    // 每条 message = 一行日志(JSON encoded text)
    const line = ev.data;
    const logBox = $("#tk-log");
    if (!logBox) { es.close(); tkSSE = null; return; }
    // 追加一行(首次替换占位文本)
    if (logBox.dataset.sseInit !== "1") {
      logBox.textContent = line;
      logBox.dataset.sseInit = "1";
    } else {
      logBox.textContent += "\n" + line;
    }
    logBox.scrollTop = logBox.scrollHeight;
  };
  es.onerror = () => {
    // 流断开(任务结束/网络中断): 回退一次轮询补全, 然后关闭
    es.close();
    if (tkSSE === es) tkSSE = null;
    if (tkSelected) showTaskDetail(tkSelected, true);
  };
  tkSSE = es;
}
async function refreshTaskView() {
  await loadTasks();
  if (tkSelected && !tkSSE) await showTaskDetail(tkSelected, true);
}
async function selectTask(kind) {
  tkSelected = kind;
  await loadTasks();
  await showTaskDetail(kind, false);
}
async function showTaskDetail(kind, keepScroll) {
  const logBox = $("#tk-log");
  const atBottom = logBox.scrollTop + logBox.clientHeight >= logBox.scrollHeight - 30;
  const d = await api(`/api/tasks/log/${kind}`).catch(()=>({lines:[]}));
  $("#tk-log-title").textContent = `运行日志 — ${kind}`;
  // D4: 若 SSE 正在推送该任务, 不覆盖日志(SSE 实时性更高)
  if (!(tkSSE && tkSSE._kind === kind && tkSSE.readyState === 1)) {
    logBox.textContent = (d.lines||[]).join("\n") || "(暂无日志)";
    logBox.dataset.sseInit = "0";
    if (!keepScroll || atBottom) logBox.scrollTop = logBox.scrollHeight;
  }
  const h = await api(`/api/tasks/history/${kind}`).catch(()=>null);
  $("#tk-hist-title").textContent = h ? h.title : "历届结果对比";
  if (!h || !(h.rows||[]).length) { $("#tk-history").innerHTML = `<div class="empty">暂无历史记录</div>`; return; }
  const cols = Object.keys(h.rows[0]);
  $("#tk-history").innerHTML = `<table><tr>${cols.map(c=>`<th class="left">${esc(c)}</th>`).join("")}</tr>` +
    h.rows.map(r=>`<tr>${cols.map(c=>{
      const v = r[c] == null ? "-" : String(r[c]);
      const cl = /^[+-]/.test(v) ? (v.startsWith("+") ? "pos" : "neg") : "";
      return `<td class="left ${cl}">${esc(v)}</td>`;
    }).join("")}</tr>`).join("") + `</table>`;
}
async function runTask(kind) {
  try {
    const r = await fetch("/api/tasks/run", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({kind})});
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    tkSelected = kind;
  } catch (e) { alert("启动失败: " + e.message); }
  await loadTasks();
  await showTaskDetail(kind, false);
  // D4: 立即建立 SSE 流, 让日志实时滚动
  const tasks = await api("/api/tasks");
  ensureSSE(tasks.find(t => t.kind === kind));
}
async function runStartupData() {
  try {
    const r = await fetch("/api/startup-data/trigger", {method:"POST"});
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.statusText);
    if (!(d.triggered||[]).length) {
      alert(`今日数据准备未启动：${d.reason||"无需运行"}`);
    }
  } catch (e) { alert("每日数据准备启动失败: " + e.message); }
  await loadTasks();
}
loaders.tasks = loadTasks;
