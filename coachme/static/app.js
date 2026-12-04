/* CoachMe front end. Plain JS, no build step. All text comes from the server's templates. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const state = { me: null, sessions: [], sid: null, period: "week", delivery: null, busy: false, draft: [], draftShot: null };
  const SHOTS = ["Front-foot drive", "Forward defensive"];
  const SHOT_IDS = { "front-foot drive": "front_foot_drive", "forward defensive": "forward_defensive" };
  const DELIVERY_IDS = { "bowler": "bowler", "bowling machine": "bowling_machine", "throwdowns": "throwdowns", "sidearm": "sidearm" };

  // ── helpers ───────────────────────────────────────────────
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  async function api(path, opts = {}) {
    const r = await fetch(path, { headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {}, ...opts });
    const data = r.headers.get("content-type")?.includes("json") ? await r.json() : null;
    if (!r.ok) throw new Error(data?.detail || `Request failed (${r.status})`);
    return data;
  }
  function toast(text) {
    const t = $("#toast"); t.textContent = text; t.hidden = false;
    clearTimeout(toast.timer); toast.timer = setTimeout(() => (t.hidden = true), 3200);
  }
  function confirmBox(title, text) {
    return new Promise((resolve) => {
      $("#modal-title").textContent = title; $("#modal-text").textContent = text; $("#modal").hidden = false;
      const done = (v) => { $("#modal").hidden = true; ok.onclick = cancel.onclick = null; resolve(v); };
      const ok = $("#modal-ok"), cancel = $("#modal-cancel");
      ok.onclick = () => done(true); cancel.onclick = () => done(false); ok.focus();
    });
  }
  const scrollDown = () => { const t = $("#thread"); requestAnimationFrame(() => (t.scrollTop = t.scrollHeight)); };

  // ── rendering: messages ───────────────────────────────────
  const BOT = '<img class="bot-avatar" src="/static/logo.svg" alt="CoachMe">';
  function chipsHtml(chips) {
    if (!chips?.length) return "";
    return `<div class="chips">${chips.map((c) => `<button class="chip" data-chip="${esc(c)}">${esc(c)}</button>`).join("")}</div>`;
  }
  function lockHtml(lock) {
    return lock ? `<div class="lock"><strong>🔒 ${esc(lock.title)}</strong><span>${esc(lock.text)}</span>
      <div class="chips"><button class="chip primary" data-action="premium">Try Premium</button></div></div>` : "";
  }
  function textBody(d) {
    let h = `<div class="text"><p>${esc(d.text)}</p></div>`;
    if (d.lines?.length) h += `<div class="text"><ul>${d.lines.map((l) => `<li>${esc(l)}</li>`).join("")}</ul></div>`;
    if (d.tip) h += `<div class="tip">${d.camera ? `<strong>${esc(d.camera)} camera.</strong> ` : ""}${esc(d.tip)}${d.link ? ` <a href="${esc(d.link.href)}" target="_blank" rel="noopener">${esc(d.link.label)}</a>` : ""}</div>`;
    h += lockHtml(d.locked);
    if (d.footnote) h += `<div class="footnote">${esc(d.footnote)}</div>`;
    return h;
  }
  function resultCard(d) {
    if (d.text) return textBody(d);
    const icon = { pass: "✅", fail: "❌", not_measured: "➖" };
    let h = `<div class="card">`;
    if (d.overridden) h += `<div class="banner">Testing mode: this clip failed the "can't analyse" checks, so these results would normally be hidden.</div>`;
    h += `<div class="card-head"><div class="ring" style="--p:${d.score ?? 0}"><b>${d.score ?? "–"}</b></div>
      <div><h4>${esc(d.shot)}</h4><p>${d.passed} of ${d.measured} checks passed${d.delivery ? ` · ${esc(d.delivery)}` : ""}</p></div></div>`;
    if (d.checks) h += `<ul class="checks">${d.checks.map((c) => `<li><span class="ic" aria-label="${esc(c.status.replace("_", " "))}">${icon[c.status]}</span>
      <div><strong>${esc(c.label)}</strong> <span>${esc(c.line)}</span></div></li>`).join("")}</ul>`;
    if (d.corrections?.length) {
      h += `<div class="corr"><h5>${d.corrections.length === 1 ? "Top correction" : "Top corrections"}</h5>${d.corrections.map((c) =>
        `<div class="corr-item"><strong>${esc(c.message)}</strong>${c.drill ? `<span class="drill">Drill: ${esc(c.drill)}</span>` : ""}</div>`).join("")}</div>`;
    } else if (d.locked) {
      h += `<div class="corr"><strong>Your free checks all passed.</strong><span class="muted">Premium shows the corrections from the other checks.</span></div>`;
    } else if (d.passed === d.measured) {
      h += `<div class="corr"><strong>Every measured check passed. Nice work.</strong></div>`;
    }
    if (d.contact || d.preview) {
      h += `<div class="media">`;
      if (d.contact) h += `<figure><img src="${esc(d.contact)}" alt="Contact frame with skeleton" loading="lazy"><figcaption>Contact frame</figcaption></figure>`;
      if (d.preview) h += `<figure><img src="${esc(d.preview)}" alt="Looping skeleton overlay at half speed" loading="lazy"><figcaption>Skeleton overlay, half speed</figcaption></figure>`;
      h += `</div>`;
    }
    if (d.locked) h += lockHtml({ title: "Unlock all corrections with Premium",
      text: `${d.locked} more correction${d.locked === 1 ? "" : "s"}, drills, the contact frame and your progress charts.` });
    if (d.did_you_mean) h += `<div class="tip">This looked like a ${esc(d.did_you_mean)} to me. If it was, start a new session for it.</div>`;
    h += `<div class="footnote">${esc(d.footnote)}</div></div>`;
    return h + chipsHtml(d.chips);
  }
  function cantCard(d) {
    if (d.text) return textBody(d);
    return `<div class="card cant"><p>${esc(d.intro)}</p><ol class="problems">${d.problems.map((p) =>
      `<li><strong>${esc(p.reason)}</strong><span class="how">How to re-film: ${esc(p.tip)}</span></li>`).join("")}</ol>
      <p class="muted small">${esc(d.outro)} <a href="${esc(d.link.href)}" target="_blank" rel="noopener">${esc(d.link.label)}</a></p></div>${chipsHtml(d.chips)}`;
  }
  function messageHtml(m) {
    if (m.role === "user") {
      if (m.kind === "clip") {
        const del = m.clip_id ? `<button class="clip-menu" data-del-clip="${m.clip_id}" aria-label="Delete clip" title="Delete clip">🗑</button>` : "";
        return `<div class="msg user"><div class="body"><div class="clip-msg"><img src="${esc(m.data.thumb)}" alt="Your clip">${del}
          <span class="name">${esc(m.data.name)}</span></div></div></div>`;
      }
      return `<div class="msg user"><div class="body"><div class="bubble">${esc(m.data.text)}</div></div></div>`;
    }
    let body;
    if (m.kind === "result") body = resultCard(m.data);
    else if (m.kind === "cant") body = cantCard(m.data);
    else if (m.kind === "upload") body = textBody(m.data) + `<div class="chips"><button class="chip primary" data-action="upload">Upload a clip</button></div>`;
    else body = textBody(m.data) + chipsHtml(m.data.chips);
    return `<div class="msg bot">${BOT}<div class="body">${body}</div></div>`;
  }
  function renderThread(messages) {
    $("#thread-inner").innerHTML = messages.map(messageHtml).join("");
    scrollDown();
  }
  function appendMessages(messages) {
    $("#thread-inner").insertAdjacentHTML("beforeend", messages.map(messageHtml).join(""));
    scrollDown();
  }
  function showTyping(text) {
    let t = $("#typing");
    if (!t) {
      $("#thread-inner").insertAdjacentHTML("beforeend", `<div class="msg bot" id="typing">${BOT}<div class="body"><div class="typing">
        <span class="dots"><i></i><i></i><i></i></span><span id="typing-text"></span></div></div></div>`);
      t = $("#typing");
    }
    $("#typing-text").textContent = text || "";
    scrollDown();
  }
  const hideTyping = () => $("#typing")?.remove();

  // ── rendering: sidebar ────────────────────────────────────
  function groupOf(created) {
    const d = new Date(created.replace(" ", "T") + "Z"), now = new Date();
    const day = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate());
    const diff = Math.round((day(now) - day(d)) / 86400000);
    if (diff <= 0) return "Today";
    if (diff === 1) return "Yesterday";
    const monday = day(now); monday.setDate(monday.getDate() - ((monday.getDay() + 6) % 7));
    if (d >= monday) return "This week";
    if (d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth()) return "This month";
    return "Older";
  }
  function renderHistory() {
    const el = $("#history");
    if (!state.sessions.length) { el.innerHTML = `<p class="empty-hist">Your sessions will appear here.</p>`; return; }
    const groups = {};
    for (const s of state.sessions) (groups[groupOf(s.created_at)] ||= []).push(s);
    el.innerHTML = ["Today", "Yesterday", "This week", "This month", "Older"].filter((g) => groups[g]).map((g) =>
      `<h3>${g}</h3>` + groups[g].map((s) => `<div class="hist-item${s.id === state.sid ? " active" : ""}">
        <a href="#s-${s.id}"><span class="t">${esc(s.shot_name)}</span><span class="s">${s.delivery ? `${esc(s.delivery_name)} · ` : ""}${esc(s.summary)}${s.clips > 1 ? ` · ${s.clips} clips` : ""}</span></a>
        <button class="more" data-del-session="${s.id}" aria-label="Delete session" title="Delete session">🗑</button></div>`).join("")).join("");
  }
  function arrowHtml(a) {
    const cls = a === "↑" ? "up" : a === "↓" ? "down" : "flat";
    return `<span class="arrow ${cls}">${a}</span>`;
  }
  function pct(x) { return `${Math.round(x * 100)}%`; }
  async function renderProgress() {
    const body = $("#progress-body");
    let p;
    const q = `period=${state.period}` + (state.delivery ? `&delivery=${encodeURIComponent(state.delivery)}` : "");
    try { p = await api(`/api/progress?${q}`); } catch (e) { body.innerHTML = `<p class="muted small">${esc(e.message)}</p>`; return; }
    if (p.locked) {
      const used = p.used, limit = p.limit;
      body.innerHTML = `<div class="lock"><strong>🔒 Progress is part of Premium</strong><span>Scores, pass rates and trend charts by day, week and month.</span>
        <div class="chips"><button class="chip primary" data-action="premium">Try Premium</button></div></div>
        <div class="small muted">Free clips this week: ${used} of ${limit}</div><div class="meter"><i style="width:${Math.min(100, (used / limit) * 100)}%"></i></div>`;
      return;
    }
    const word = { day: "yesterday", week: "last week", month: "last month" }[state.period];
    let h = "";
    if (p.deliveries.length > 1) {
      h += `<label class="small muted deliv">Compare sessions against
        <select id="delivery-select">${p.deliveries.map((d) => `<option value="${esc(d.id)}"${d.id === p.delivery ? " selected" : ""}>${esc(d.name)}</option>`).join("")}</select></label>`;
    } else if (p.delivery) {
      h += `<p class="small muted deliv">Sessions against: ${esc(p.delivery_name)}</p>`;
    }
    h += `<div class="stats"><div class="stat"><b>${p.analysed}</b><span>clips analysed</span></div>
      <div class="stat"><b>${p.days}</b><span>days practised</span></div><div class="stat"><b>${p.streak}</b><span>day streak</span></div></div>`;
    h += `<div class="score-line"><span class="muted">Score</span><b>${p.score === null ? "–" : Math.round(p.score)}</b>${arrowHtml(p.score_arrow)}
      <span class="muted small">${p.score_delta === null ? `no clips ${word}` : `${p.score_delta >= 0 ? "+" : ""}${Math.round(p.score_delta)} vs ${word}`}</span></div>`;
    if (p.checks.length) h += `<ul class="checklist">${p.checks.map((c) => `<li><span>${esc(c.label)}</span><span class="r">${pct(c.rate)} ${arrowHtml(c.arrow)}</span></li>`).join("")}</ul>`;
    else h += `<p class="muted small">No analysed clips this ${state.period} yet.</p>`;
    if (p.most_improved || p.needs_work) {
      h += `<div class="callouts">`;
      if (p.most_improved) h += `<div class="callout"><strong>Most improved</strong>${esc(p.most_improved.label)} (+${Math.round(p.most_improved.delta * 100)} pts)</div>`;
      if (p.needs_work) h += `<div class="callout"><strong>Needs work</strong>${esc(p.needs_work.label)} (${pct(p.needs_work.rate)} pass)</div>`;
      h += `</div>`;
    }
    h += `<div class="charts">${p.charts.map((c) => `<figure class="chart"><figcaption>${esc(c.label)}${c.units ? ` · ${esc(c.units)}` : ""}</figcaption>${c.svg}</figure>`).join("")}</div>`;
    body.innerHTML = h;
    const sel = $("#delivery-select");
    if (sel) sel.onchange = () => { state.delivery = sel.value; renderProgress(); };
  }
  function renderMe() {
    const m = state.me;
    $("#user-name").textContent = m.name; $("#user-initial").textContent = m.name[0].toUpperCase();
    const b = $("#tier-badge"); b.textContent = m.tier === "premium" ? "Premium" : "Free"; b.classList.toggle("premium", m.tier === "premium");
    document.querySelectorAll("#tier-seg button").forEach((x) => x.classList.toggle("on", x.dataset.tier === m.tier));
    $("#ignore-guard").checked = m.ignore_guard;
  }
  function setTitle() {
    const s = state.sessions.find((x) => x.id === state.sid);
    $("#topbar-shot").textContent = s ? `· ${s.shot_name}${s.delivery ? ` · ${s.delivery_name}` : ""}${s.camera_name ? ` · ${s.camera_name}` : ""}` : "";
  }

  // ── flows ─────────────────────────────────────────────────
  function newDraft() {
    state.sid = null; state.draft = []; state.draftShot = null;
    if (location.hash) history.replaceState(null, "", location.pathname);
    renderThread([{ role: "bot", kind: "text", data: { text: "Hi! What are you working on today?", chips: SHOTS } }]);
    renderHistory(); setTitle(); closeSide(); $("#input").focus();
  }
  async function openSession(id) {
    try {
      const r = await api(`/api/sessions/${id}`);
      state.sid = id; renderThread(r.messages); renderHistory(); setTitle(); closeSide();
    } catch { newDraft(); }
  }
  async function refreshSide() {
    state.sessions = await api("/api/sessions"); renderHistory(); setTitle(); renderProgress();
  }
  async function startSession(text, shot, delivery) {
    const r = await api("/api/sessions", { method: "POST", body: JSON.stringify({ text, shot, delivery }) });
    if (!r.session) {
      if (r.shot) state.draftShot = r.shot;
      appendMessages([{ role: "user", kind: "text", data: { text } }, r.reply]); return;
    }
    state.sid = r.session.id; state.draftShot = null; state.delivery = r.session.delivery;
    history.replaceState(null, "", `#s-${state.sid}`);
    await refreshSide(); renderThread(r.messages);
  }
  async function send(text) {
    text = text.trim();
    if (!text || state.busy) return;
    if (!state.sid) {
      const shot = SHOT_IDS[text.toLowerCase()];
      if (shot) { state.draftShot = null; return startSession(text, shot); }
      return startSession(text, state.draftShot || undefined, DELIVERY_IDS[text.toLowerCase()]);
    }
    if (/^upload( another)?( a)? clip$/i.test(text)) return $("#file").click();
    const r = await api(`/api/sessions/${state.sid}/messages`, { method: "POST", body: JSON.stringify({ text }) });
    appendMessages(r.messages);
  }
  async function upload(file) {
    if (!file) return;
    if (!state.sid) {
      appendMessages([{ role: "bot", kind: "text", data: { text: "First tell me which shot you're working on, then upload your clip.", chips: SHOTS } }]);
      return;
    }
    if (state.busy) { toast("Still analysing your last clip…"); return; }
    state.busy = true;
    const fd = new FormData(); fd.append("file", file);
    showTyping("Uploading…");
    try {
      const r = await api(`/api/sessions/${state.sid}/clips`, { method: "POST", body: fd });
      hideTyping(); appendMessages(r.messages);
      if (r.job) {
        showTyping("Getting your clip ready…");
        for (;;) {
          await new Promise((res) => setTimeout(res, 400));
          const j = await api(`/api/jobs/${r.job}`);
          if (j.status === "done") { hideTyping(); await openSession(state.sid); break; }
          showTyping(j.stage);
        }
      }
      state.me = await api("/api/me"); renderMe(); await refreshSide();
    } catch (e) {
      hideTyping(); appendMessages([{ role: "bot", kind: "text", data: { text: e.message, chips: ["Upload another clip"] } }]);
    } finally { state.busy = false; $("#file").value = ""; }
  }
  async function setSettings(patch) {
    state.me = await api("/api/settings", { method: "POST", body: JSON.stringify(patch) }); renderMe();
    await renderProgress();
    if (state.sid) await openSession(state.sid);
  }

  // ── sidebar (phone) ───────────────────────────────────────
  function openSide() { $("#app").classList.add("side-open"); $("#scrim").hidden = false; }
  function closeSide() { $("#app").classList.remove("side-open"); $("#scrim").hidden = true; }

  // ── events ────────────────────────────────────────────────
  document.addEventListener("click", async (e) => {
    const chip = e.target.closest("[data-chip]");
    if (chip) { e.preventDefault(); return send(chip.dataset.chip); }
    const act = e.target.closest("[data-action]");
    if (act?.dataset.action === "upload") return $("#file").click();
    if (act?.dataset.action === "premium") return setSettings({ tier: "premium" }).then(() => toast("Premium is on (testing)"));
    const dc = e.target.closest("[data-del-clip]");
    if (dc && await confirmBox("Delete this clip?", "Its video, pose data and report are removed. This can't be undone.")) {
      await api(`/api/clips/${dc.dataset.delClip}`, { method: "DELETE" }); await openSession(state.sid); await refreshSide(); toast("Clip deleted");
      return;
    }
    const ds = e.target.closest("[data-del-session]");
    if (ds) {
      e.preventDefault();
      if (await confirmBox("Delete this session?", "All its clips, videos, pose data and reports are removed. This can't be undone.")) {
        const id = Number(ds.dataset.delSession);
        await api(`/api/sessions/${id}`, { method: "DELETE" });
        if (id === state.sid) newDraft();
        await refreshSide(); toast("Session deleted");
      }
    }
  });
  $("#new-session").onclick = newDraft;
  $("#brand").onclick = (e) => { e.preventDefault(); newDraft(); };
  $("#open-side").onclick = openSide; $("#close-side").onclick = closeSide; $("#scrim").onclick = closeSide;
  window.addEventListener("hashchange", () => {
    const m = location.hash.match(/^#s-(\d+)$/);
    if (m && Number(m[1]) !== state.sid) openSession(Number(m[1]));
  });
  $("#period").onclick = (e) => {
    const b = e.target.closest("button[data-period]"); if (!b) return;
    state.period = b.dataset.period;
    document.querySelectorAll("#period button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    renderProgress();
  };
  $("#user-btn").onclick = () => { const m = $("#settings-menu"); m.hidden = !m.hidden; $("#user-btn").setAttribute("aria-expanded", String(!m.hidden)); };
  document.addEventListener("click", (e) => { if (!e.target.closest(".side-foot")) $("#settings-menu").hidden = true; });
  $("#tier-seg").onclick = (e) => { const b = e.target.closest("button[data-tier]"); if (b) setSettings({ tier: b.dataset.tier }); };
  $("#ignore-guard").onchange = (e) => setSettings({ ignore_guard: e.target.checked });

  const input = $("#input");
  const grow = () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 160) + "px"; $("#send").disabled = !input.value.trim(); };
  input.addEventListener("input", grow);
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); } });
  $("#composer").onsubmit = (e) => { e.preventDefault(); const v = input.value; input.value = ""; grow(); send(v).catch((err) => toast(err.message)); };
  $("#attach").onclick = () => $("#file").click();
  $("#file").onchange = (e) => upload(e.target.files[0]);

  const main = $("#main"); let depth = 0;
  main.addEventListener("dragenter", (e) => { if ([...e.dataTransfer.types].includes("Files")) { depth++; $("#drop").hidden = false; } });
  main.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; $("#drop").hidden = true; } });
  main.addEventListener("dragover", (e) => e.preventDefault());
  main.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; $("#drop").hidden = true; upload(e.dataTransfer.files[0]); });

  // ── boot ──────────────────────────────────────────────────
  (async () => {
    state.me = await api("/api/me"); renderMe();
    await refreshSide();
    const m = location.hash.match(/^#s-(\d+)$/);
    if (m) await openSession(Number(m[1])); else newDraft();
  })().catch((e) => toast(e.message));
})();
