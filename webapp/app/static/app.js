"use strict";
const $ = (s) => document.querySelector(s);
const state = { cfg: null, me: null, matters: [], current: null, busy: false, adminUser: null };

// ------------------------------------------------------------------ helpers
async function api(path, opts = {}) {
  const res = await fetch(path, {
    method: opts.method || "GET", credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-Requested-With": "fetch" },
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (opts.raw) return res;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(errorText(data, res.status));
  return data;
}
function errorText(data, status) {
  if (typeof data.detail === "string") return data.detail;
  if (Array.isArray(data.detail)) return data.detail.map((d) => d.msg).join("; ");
  return `Something went wrong (${status})`;
}
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast.timer); toast.timer = setTimeout(() => t.classList.add("hidden"), 4500);
}
function esc(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
const fmt = (n) => Number(n || 0).toLocaleString("en-IN");
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

// Small, safe Markdown: everything is HTML-escaped first, then a few patterns are turned into tags.
function md(src) {
  const blocks = [];
  let s = esc(src).replace(/```[^\n]*\n([\s\S]*?)(```|$)/g, (_, code) => { blocks.push(code); return `\u0000${blocks.length - 1}\u0000`; });
  const inline = (t) => t.replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  const out = []; let list = null;
  const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
  for (const line of s.split("\n")) {
    let m;
    if ((m = line.match(/^\u0000(\d+)\u0000$/))) { close(); out.push(`<pre><code>${blocks[+m[1]]}</code></pre>`); }
    else if ((m = line.match(/^(#{1,3})\s+(.*)/))) { close(); out.push(`<h3>${inline(m[2])}</h3>`); }
    else if ((m = line.match(/^\s*[-*•]\s+(.*)/))) { if (list !== "ul") { close(); out.push("<ul>"); list = "ul"; } out.push(`<li>${inline(m[1])}</li>`); }
    else if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) { if (list !== "ol") { close(); out.push("<ol>"); list = "ol"; } out.push(`<li>${inline(m[1])}</li>`); }
    else if (!line.trim()) { close(); }
    else { close(); out.push(`<p>${inline(line)}</p>`); }
  }
  close();
  return out.join("").replace(/\u0000(\d+)\u0000/g, (_, i) => `<pre><code>${blocks[+i]}</code></pre>`);
}

// ------------------------------------------------------------------ start
document.addEventListener("DOMContentLoaded", async () => {
  state.cfg = await api("/api/config");
  document.title = state.cfg.site_name;
  document.querySelectorAll(".brand-name").forEach((e) => { if (!e.closest("#admin")) e.textContent = state.cfg.site_name; });
  bindAuth(); bindChat(); bindAdmin();
  try { state.me = await api("/api/me"); } catch { state.me = null; }
  route();
  const q = new URLSearchParams(location.search);
  if (q.get("paid") === "1") { toast("Thank you! Your plan is updated as soon as the payment is confirmed."); history.replaceState({}, "", "/"); setTimeout(refreshMe, 4000); }
});

function route() {
  ["#auth", "#chat", "#admin"].forEach((s) => $(s).classList.add("hidden"));
  if (!state.me) return $("#auth").classList.remove("hidden");
  if (location.pathname === "/admin" && state.me.role === "admin") { $("#admin").classList.remove("hidden"); return loadAdmin(); }
  $("#chat").classList.remove("hidden");
  renderMe(); loadMatters();
}

// ------------------------------------------------------------------ auth
function bindAuth() {
  let mode = "login";
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
    mode = b.dataset.tab;
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".reg-only").forEach((x) => x.classList.toggle("hidden", mode !== "register"));
    $("#auth-form [name=name]").required = mode === "register";
    $("#auth-form [name=password]").autocomplete = mode === "register" ? "new-password" : "current-password";
    $("#auth-submit").textContent = mode === "register" ? "Create account" : "Sign in";
    $("#auth-error").textContent = "";
  }));
  $("#auth-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = new FormData(e.target), body = Object.fromEntries(f.entries());
    $("#auth-submit").disabled = true; $("#auth-error").textContent = "";
    try {
      state.me = await api(mode === "register" ? "/api/auth/register" : "/api/auth/login",
        { method: "POST", body: mode === "register" ? body : { email: body.email, password: body.password } });
      e.target.reset(); route();
    } catch (err) { $("#auth-error").textContent = err.message; }
    $("#auth-submit").disabled = false;
  });
  $("#logout").addEventListener("click", async () => { await api("/api/auth/logout", { method: "POST" }); state.me = null; state.current = null; location.href = "/"; });
}

// ------------------------------------------------------------------ usage
async function refreshMe() { try { state.me = await api("/api/me"); renderMe(); } catch {} }
function renderMe() {
  const m = state.me;
  $("#user-name").textContent = m.name;
  $("#admin-link").classList.toggle("hidden", m.role !== "admin");
  $("#plan-name").textContent = m.plan_name;
  const total = m.monthly_allowance + m.extra_tokens, left = m.remaining;
  const pct = total ? Math.max(0, Math.min(100, (left / total) * 100)) : 0;
  const fill = $("#meter-fill"); fill.style.width = pct + "%";
  fill.className = left <= 0 ? "out" : pct < 15 ? "low" : "";
  $("#usage-text").textContent = `${fmt(left)} tokens left` + (m.extra_tokens > 0 ? ` (incl. ${fmt(m.extra_tokens)} extra)` : "") +
    (m.plan_expires_at && m.plan !== "free" ? ` · renews/ends ${new Date(m.plan_expires_at).toLocaleDateString()}` : "");
  updateCount();
}

// ------------------------------------------------------------------ matters
function bindChat() {
  $("#new-matter").addEventListener("click", () => openMatterDialog());
  $("#empty-new").addEventListener("click", () => openMatterDialog());
  let t; $("#search").addEventListener("input", () => { clearTimeout(t); t = setTimeout(loadMatters, 250); });
  $("#toggle-side").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
  $("#rename").addEventListener("click", () => openMatterDialog(state.current));
  $("#delete").addEventListener("click", deleteMatter);
  $("#upgrade").addEventListener("click", openPlans);
  $("#plans-close").addEventListener("click", () => $("#plans-dialog").close());
  $("#manage-sub").addEventListener("click", async () => { try { location.href = (await api("/api/billing/portal", { method: "POST" })).url; } catch (e) { toast(e.message); } });
  const q = $("#question");
  q.addEventListener("input", () => { q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight, 240) + "px"; updateCount(); });
  q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#composer").requestSubmit(); } });
  $("#composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });
}

async function loadMatters() {
  const q = $("#search").value.trim();
  state.matters = await api("/api/matters" + (q ? "?q=" + encodeURIComponent(q) : ""));
  renderMatters();
}
function renderMatters() {
  const nav = $("#matter-list"); nav.replaceChildren();
  const groups = new Map();
  for (const m of state.matters) { const k = m.client_name; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(m); }
  if (!groups.size) nav.append(el("div", "muted tiny", $("#search").value ? "No matches" : "No matters yet"));
  for (const [client, list] of groups) {
    const g = el("div", "client"), h = el("div", "client-name");
    h.append(el("span", "ellipsis", client), el("span", "", String(list.length)));
    g.append(h);
    for (const m of list) {
      const b = el("button", "matter" + (state.current && state.current.id === m.id ? " active" : ""), m.title);
      b.title = `${client} — ${m.title}`;
      b.addEventListener("click", () => { $("#sidebar").classList.remove("open"); openMatter(m.id); });
      g.append(b);
    }
    nav.append(g);
  }
}
function openMatterDialog(existing) {
  const d = $("#matter-dialog"), f = $("#matter-form");
  $("#matter-dialog-title").textContent = existing ? "Rename matter" : "New matter";
  f.client_name.value = existing ? existing.client_name : "";
  f.title.value = existing ? existing.title : "";
  d.returnValue = ""; d.showModal(); f.client_name.focus();
  d.onclose = async () => {
    if (d.returnValue !== "ok") return;
    const body = { client_name: f.client_name.value.trim(), title: f.title.value.trim() };
    try {
      if (existing) { await api(`/api/matters/${existing.id}`, { method: "PATCH", body: { client_name: body.client_name, title: body.title || existing.title } }); await openMatter(existing.id); }
      else { const m = await api("/api/matters", { method: "POST", body }); await openMatter(m.id); $("#question").focus(); }
      loadMatters();
    } catch (e) { toast(e.message); }
  };
}
async function deleteMatter() {
  const m = state.current; if (!m) return;
  if (!confirm(`Delete "${m.title}" for ${m.client_name}? Its chat history is deleted too.`)) return;
  await api(`/api/matters/${m.id}`, { method: "DELETE" });
  state.current = null; showMatter(null); loadMatters();
}
async function openMatter(id) {
  try { state.current = await api(`/api/matters/${id}`); } catch (e) { return toast(e.message); }
  showMatter(state.current); renderMatters();
}
function showMatter(m) {
  const box = $("#messages"); box.replaceChildren();
  $("#composer").classList.toggle("hidden", !m); $("#head-actions").classList.toggle("hidden", !m);
  $("#head-client").textContent = m ? m.client_name : ""; $("#head-title").textContent = m ? m.title : "";
  if (!m) { box.append(emptyState()); return; }
  if (!m.messages.length) {
    const hint = el("div", "empty");
    hint.append(el("h2", "", m.title), el("p", "muted", `Ask anything about ${m.client_name}'s matter. You can paste a judgment or an order and ask questions about it.`));
    box.append(hint);
  }
  for (const msg of m.messages) box.append(messageEl(msg.role, msg.content, msg.tokens));
  box.scrollTop = box.scrollHeight;
}
function emptyState() {
  const e = el("div", "empty"); e.append(el("h2", "", "Start with a client matter"),
    el("p", "muted", "Create a matter for each client. Your questions and answers are saved in it."));
  const b = el("button", "primary", "+ New matter"); b.addEventListener("click", () => openMatterDialog()); e.append(b); return e;
}
function messageEl(role, content, tokens) {
  const w = el("div", "msg " + role), a = el("div", "avatar", role === "user" ? (state.me.name[0] || "U").toUpperCase() : "AI"), b = el("div", "bubble");
  if (role === "user") b.append(el("div", "user-text", content)); else b.innerHTML = md(content);
  if (role === "assistant" && tokens) b.append(el("div", "meta", `${fmt(tokens)} tokens`));
  w.append(a, b); return w;
}
function updateCount() {
  if (!state.me) return;
  const n = $("#question").value.length, max = state.me.max_input_chars;
  $("#char-count").textContent = `${fmt(n)} / ${fmt(max)} characters`;
  $("#char-count").classList.toggle("danger", n > max);
}

async function send() {
  const q = $("#question"), text = q.value.trim();
  if (!text || state.busy || !state.current) return;
  if (text.length > state.me.max_input_chars) return toast(`Your plan allows ${fmt(state.me.max_input_chars)} characters per question. Shorten it or upgrade.`);
  if (state.me.remaining <= 0) { openPlans(); return toast("You have no tokens left this month."); }
  state.busy = true; $("#send").disabled = true;
  const box = $("#messages"); box.querySelector(".empty")?.remove();
  box.append(messageEl("user", text));
  const ans = messageEl("assistant", ""), bubble = ans.querySelector(".bubble");
  bubble.classList.add("typing"); box.append(ans); box.scrollTop = box.scrollHeight;
  q.value = ""; q.style.height = "auto"; updateCount();
  let full = "";
  const slow = setTimeout(() => { if (!full) bubble.textContent = "Starting the AI model… the first answer after a quiet period can take about 3 minutes."; }, 6000);
  try {
    // The model sleeps when nobody uses it. Wake it first: each call waits at most ~60 s.
    let ready = false;
    for (let i = 0; i < 12 && !ready; i++) ready = (await api("/api/model/wake", { method: "POST" })).ready;
    if (!ready) throw new Error("The AI model did not start. Please try again in a few minutes.");
    const res = await api(`/api/matters/${state.current.id}/ask`, { method: "POST", body: { question: text }, raw: true });
    if (!res.ok) { const d = await res.json().catch(() => ({})); throw new Error(errorText(d, res.status)); }
    const reader = res.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 2);
        if (!line.startsWith("data:")) continue;
        const ev = JSON.parse(line.slice(5));
        if (ev.type === "start") { $("#head-title").textContent = ev.title; state.current.title = ev.title; }
        else if (ev.type === "delta") { full += ev.text; bubble.innerHTML = md(full); box.scrollTop = box.scrollHeight; }
        else if (ev.type === "error") toast(ev.message);
        else if (ev.type === "done") { if (ev.balance) { Object.assign(state.me, ev.balance); renderMe(); }
          if (ev.tokens && full) bubble.append(el("div", "meta", `${fmt(ev.tokens)} tokens`)); }
      }
    }
    if (!full) bubble.innerHTML = md("_No answer. Please try again._");
  } catch (e) {
    ans.remove(); toast(e.message); q.value = text; updateCount();
  } finally {
    clearTimeout(slow); bubble.classList.remove("typing"); state.busy = false; $("#send").disabled = false; loadMatters();
  }
}

// ------------------------------------------------------------------ plans
function openPlans() {
  const box = $("#plans"); box.replaceChildren();
  const perks = { free: ["Short questions", "Saved chats by client"], pro_monthly: ["Long documents and judgments", "Saved chats by client", "Cancel any time"], pro_yearly: ["Everything in Pro monthly", "Save 9 USD compared with monthly"] };
  for (const [key, p] of Object.entries(state.cfg.plans)) {
    const c = el("div", "plan" + (state.me.plan === key ? " current" : ""));
    c.append(el("b", "", p.name), el("div", "price", key === "free" ? "0 USD" : p.price));
    const ul = el("ul");
    [`${fmt(p.tokens_per_month)} tokens / month`, `Questions up to ${fmt(p.max_input_chars)} characters`, ...(perks[key] || [])].forEach((t) => ul.append(el("li", "", t)));
    c.append(ul);
    if (state.me.plan === key) c.append(el("button", "", "Current plan"));
    else if (key !== "free") {
      const b = el("button", "primary", "Choose " + p.name);
      b.addEventListener("click", async () => { b.disabled = true; try { location.href = (await api("/api/billing/checkout", { method: "POST", body: { plan: key } })).url; } catch (e) { toast(e.message); b.disabled = false; } });
      c.append(b);
    }
    c.lastChild.disabled = c.lastChild.textContent === "Current plan";
    box.append(c);
  }
  $("#plans-note").textContent = state.cfg.billing ? "Payments are processed securely by Stripe." : "Online payment isn't set up yet: contact the admin to upgrade.";
  $("#manage-sub").classList.toggle("hidden", !(state.cfg.billing && state.me.has_subscription));
  $("#plans-dialog").showModal();
}

// ------------------------------------------------------------------ admin
function bindAdmin() {
  let t; $("#user-search").addEventListener("input", () => { clearTimeout(t); t = setTimeout(loadUsers, 250); });
  $("#ud-close").addEventListener("click", () => $("#user-dialog").close());
  $("#ud-plan").addEventListener("submit", async (e) => {
    e.preventDefault(); const f = e.target;
    const body = { plan: f.plan.value, note: f.note.value }; if (f.plan_days.value) body.plan_days = +f.plan_days.value;
    await adminUpdate(() => api(`/api/admin/users/${state.adminUser.id}`, { method: "PATCH", body }), "Plan updated");
  });
  $("#ud-tokens").addEventListener("submit", async (e) => {
    e.preventDefault(); const f = e.target;
    await adminUpdate(() => api(`/api/admin/users/${state.adminUser.id}/tokens`, { method: "POST", body: { amount: +f.amount.value, note: f.note.value } }), "Tokens updated");
    f.reset();
  });
  $("#ud-role").addEventListener("click", () => adminUpdate(() => api(`/api/admin/users/${state.adminUser.id}`, { method: "PATCH", body: { role: state.adminUser.role === "admin" ? "user" : "admin" } }), "Role changed"));
  $("#ud-disable").addEventListener("click", () => adminUpdate(() => api(`/api/admin/users/${state.adminUser.id}`, { method: "PATCH", body: { disabled: !state.adminUser.disabled } }), "Access changed"));
}
async function loadAdmin() {
  const s = await api("/api/admin/stats"), box = $("#stats"); box.replaceChildren();
  const card = (label, v) => { const c = el("div", "stat"); c.append(el("b", "", v), el("span", "muted", label)); return c; };
  box.append(card("Users", fmt(s.users)), card("Pro users", fmt((s.by_plan.pro_monthly || 0) + (s.by_plan.pro_yearly || 0))),
    card("Questions this month", fmt(s.questions_this_month)), card("Tokens this month", fmt(s.tokens_this_month)));
  loadUsers();
}
async function loadUsers() {
  const q = $("#user-search").value.trim(), users = await api("/api/admin/users" + (q ? "?q=" + encodeURIComponent(q) : ""));
  const body = $("#user-rows"); body.replaceChildren();
  for (const u of users) {
    const tr = el("tr"), who = el("td"); who.append(el("div", "", u.name), el("div", "muted tiny", u.email));
    const plan = el("td"); plan.append(el("span", "badge" + (u.plan !== "free" ? " pro" : ""), u.plan_name));
    if (u.plan_expires_at && u.plan !== "free") plan.append(el("div", "muted tiny", "until " + new Date(u.plan_expires_at).toLocaleDateString()));
    const st = el("td"); st.append(el("span", "badge" + (u.disabled ? " off" : ""), u.disabled ? "disabled" : u.role));
    const act = el("td"), b = el("button", "", "Manage"); b.addEventListener("click", () => openUser(u.id)); act.append(b);
    tr.append(who, el("td", "", u.user_type), plan, el("td", "", `${fmt(u.used_this_month)} / ${fmt(u.monthly_allowance)}`), el("td", "", fmt(u.extra_tokens)), st, act);
    body.append(tr);
  }
  if (!users.length) { const tr = el("tr"), td = el("td", "muted", "No users found"); td.colSpan = 7; tr.append(td); body.append(tr); }
}
async function openUser(id) {
  state.adminUser = await api(`/api/admin/users/${id}`); renderUser(); $("#user-dialog").showModal();
}
function renderUser() {
  const u = state.adminUser;
  $("#ud-title").textContent = `${u.name} — ${u.email}`;
  $("#ud-summary").textContent = `${u.user_type} · ${u.plan_name}${u.plan_expires_at && u.plan !== "free" ? " until " + new Date(u.plan_expires_at).toLocaleDateString() : ""} · ` +
    `used ${fmt(u.used_this_month)} of ${fmt(u.monthly_allowance)} this month · ${fmt(u.extra_tokens)} extra tokens · ${fmt(u.remaining)} left · ${u.matters} matters`;
  $("#ud-plan").plan.value = u.plan_set;
  $("#ud-role").textContent = u.role === "admin" ? "Remove admin" : "Make admin";
  $("#ud-disable").textContent = u.disabled ? "Enable account" : "Disable account";
  const h = $("#ud-history"); h.replaceChildren();
  for (const x of u.history) h.append(el("li", "", `${new Date(x.at).toLocaleString()} — ${x.amount ? (x.amount > 0 ? "+" : "") + fmt(x.amount) + " tokens · " : ""}${x.note}${x.by_admin ? "" : " (automatic)"}`));
  if (!u.history.length) h.append(el("li", "", "No changes yet"));
}
async function adminUpdate(fn, msg) {
  try { await fn(); state.adminUser = await api(`/api/admin/users/${state.adminUser.id}`); renderUser(); toast(msg); loadUsers(); }
  catch (e) { toast(e.message); }
}
