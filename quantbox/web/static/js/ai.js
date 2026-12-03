/* ---------- AI复核 ---------- */
function mdToHtml(src) {
  const lines = String(src||"").split(/\r?\n/);
  let html = "", i = 0, inList = false;
  const inline = s => esc(s)
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
  const closeList = () => { if (inList) { html += "</ul>"; inList = false; } };
  while (i < lines.length) {
    const ln = lines[i];
    // 表格: 当前行含|且下一行是分隔行
    if (ln.trim().startsWith("|") && i+1 < lines.length && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i+1]) && lines[i+1].includes("-")) {
      closeList();
      const cells = l => l.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
      html += "<table><tr>" + cells(ln).map(c=>`<th class="left">${inline(c)}</th>`).join("") + "</tr>";
      i += 2;
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        html += "<tr>" + cells(lines[i]).map(c=>`<td class="left">${inline(c)}</td>`).join("") + "</tr>";
        i++;
      }
      html += "</table>";
      continue;
    }
    if (/^###\s/.test(ln)) { closeList(); html += `<h3>${inline(ln.slice(4))}</h3>`; }
    else if (/^##\s/.test(ln)) { closeList(); html += `<h2>${inline(ln.slice(3))}</h2>`; }
    else if (/^#\s/.test(ln)) { closeList(); html += `<h1>${inline(ln.slice(2))}</h1>`; }
    else if (/^>\s?/.test(ln)) { closeList(); html += `<blockquote>${inline(ln.replace(/^>\s?/, ""))}</blockquote>`; }
    else if (/^\s*[-*]\s+/.test(ln)) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${inline(ln.replace(/^\s*[-*]\s+/, ""))}</li>`;
    }
    else if (ln.trim() === "") { closeList(); }
    else { closeList(); html += `<p>${inline(ln)}</p>`; }
    i++;
  }
  closeList();
  return html;
}
let aiRawContent = "";
async function loadAi() {
  try {
    const cfg = await api("/api/ai/config");
    $("#ai-base").value = cfg.base_url || "";
    $("#ai-model").value = cfg.model || "";
    $("#ai-cfg-status").textContent = cfg.configured ? `已配置 (key: ${cfg.key_masked})` : "未配置 — 保存后可一键复核, 不配置则生成提示词文件";
  } catch (e) { $("#ai-cfg-status").textContent = "配置读取失败: " + e.message; }
  try {
    const d = await api("/api/screens");
    $("#ai-date").innerHTML = d.dates.map(x=>`<option>${esc(x)}</option>`).join("") || "<option value=''>无选股报告</option>";
  } catch (e) {}
  await refreshAiHistory();
}
async function refreshAiHistory(selectName) {
  const list = await api("/api/ai/reviews").catch(()=>[]);
  const sel = $("#ai-history");
  if (!list.length) { sel.innerHTML = "<option value=''>暂无历史报告</option>"; return; }
  sel.innerHTML = list.map(f=>`<option value="${esc(f.name)}">${f.kind==="review"?"[AI报告]":"[提示词]"} ${esc(f.name)} (${esc(f.mtime)})</option>`).join("");
  sel.onchange = async () => showAiFile(sel.value);
  await showAiFile(selectName || list[0].name);
  if (selectName) sel.value = selectName;
}
async function showAiFile(name) {
  if (!name) return;
  const d = await api("/api/ai/review/"+encodeURIComponent(name)).catch(e=>({content:"读取失败: "+e.message}));
  aiRawContent = d.content || "";
  $("#ai-content").innerHTML = mdToHtml(aiRawContent);
}
$("#ai-save").onclick = async () => {
  const body = {base_url: $("#ai-base").value, api_key: $("#ai-key").value, model: $("#ai-model").value};
  try {
    const r = await fetch("/api/ai/config", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    $("#ai-key").value = "";
    loadAi();
  } catch (e) { $("#ai-cfg-status").textContent = "保存失败: " + e.message; }
};
$("#ai-fetch-models").onclick = async () => {
  const btn = $("#ai-fetch-models"), st = $("#ai-cfg-status");
  btn.disabled = true;
  st.textContent = "拉取模型列表中...";
  try {
    const d = await api("/api/ai/models");
    $("#ai-models-list").innerHTML = d.models.map(m=>`<option value="${esc(m)}">`).join("");
    st.textContent = `获取到 ${d.models.length} 个模型, 在model输入框点击/输入即可选择`;
    if (d.models.length && !$("#ai-model").value) $("#ai-model").value = d.models[0];
  } catch (e) { st.textContent = "拉取失败: " + e.message; }
  btn.disabled = false;
};
$("#ai-run").onclick = async () => {
  const btn = $("#ai-run"), st = $("#ai-run-status");
  btn.disabled = true;
  st.textContent = "复核中... 调用大模型最长约3分钟, 请勿关闭页面";
  try {
    const r = await fetch("/api/ai/run", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({date: $("#ai-date").value})});
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const d = await r.json();
    st.textContent = d.mode === "api" ? "复核完成" : "未配置API, 已生成提示词文件(可复制到聊天AI)";
    await refreshAiHistory(d.name);
  } catch (e) { st.textContent = "失败: " + e.message; }
  btn.disabled = false;
};
$("#ai-copy").onclick = async () => {
  if (!aiRawContent) return;
  try { await navigator.clipboard.writeText(aiRawContent); $("#ai-copy").textContent = "已复制"; }
  catch (e) { $("#ai-copy").textContent = "复制失败"; }
  setTimeout(()=>{ $("#ai-copy").textContent = "复制原文"; }, 1500);
};
loaders.ai = loadAi;
