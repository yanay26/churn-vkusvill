// Интерфейс системы: вход, главная, «О модели», «История», «Пользователи». Данные приходят от сервера FastAPI

const state = {
  token: localStorage.getItem("token"),
  username: localStorage.getItem("username"),
  role: localStorage.getItem("role"),   // analyst, manager или admin
  runId: localStorage.getItem("runId"),
  run: null,           // итоги текущего запуска
  file: null,          // выбранный файл
  filters: { risk_group: "", client_type: "", reason: "", q: "" },
  page: 1,
  pageSize: 10,
  selected: null,      // клиент, по которому открыто объяснение
  cut: 0,              // выбранный разрез в «Отток по сегментам»
  model: null,         // данные «О модели»
  recs: {},            // рекомендации модели: «запуск:клиент» -> ответ
};

const view = document.getElementById("view");
const freshFilters = () => ({ risk_group: "", client_type: "", reason: "", q: "" });
const REASONS = ["новый клиент", "давно не покупал", "снизил частоту", "снизил средний чек", "снизил сумму", "редко покупает", "другое"];
const cap1 = (s) => String(s ?? "").charAt(0).toUpperCase() + String(s ?? "").slice(1);

// Значки в заголовках карточек (контур, цвет задаётся классом .ico)
const ICONS = {
  upload: '<path d="M12 16V4"/><path d="M7 9l5-5 5 5"/><path d="M5 20h14"/>',
  results: '<path d="M5 20V10M12 20V4M19 20v-7"/>',
  churn: '<path d="M16 19v-1a4 4 0 0 0-4-4H7a4 4 0 0 0-4 4v1"/><circle cx="9.5" cy="7.5" r="3.5"/><path d="M17 11l4 4M21 11l-4 4"/>',
  users: '<path d="M17 19v-1a4 4 0 0 0-4-4H7a4 4 0 0 0-4 4v1"/><circle cx="10" cy="7.5" r="3.5"/><path d="M21 19v-1a4 4 0 0 0-3-3.8M16 4.2a3.5 3.5 0 0 1 0 6.6"/>',
  wallet: '<rect x="3" y="6" width="18" height="13" rx="2"/><path d="M3 10h18"/><path d="M16 15h2"/>',
  pie: '<path d="M12 3a9 9 0 1 0 9 9h-9z"/><path d="M15 3.5A9 9 0 0 1 20.5 9H15z"/>',
  list: '<path d="M4 6h16M4 12h10M4 18h6"/>',
  user: '<path d="M17 19v-1a4 4 0 0 0-4-4H7a4 4 0 0 0-4 4v1"/><circle cx="10" cy="7.5" r="3.5"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>',
  segments: '<path d="M5 20V12M12 20V6M19 20v-9"/>',
  trend: '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
  file: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h6"/>',
  star: '<path d="M12 3l2.6 5.6 6 .7-4.5 4.1 1.2 6L12 16.5 6.7 19.4l1.2-6L3.4 9.3l6-.7z"/>',
  gem: '<path d="M6 3h12l3 6-9 12L3 9z"/><path d="M3 9h18"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
};
const icon = (name, size = 22) => `<svg class="ico" width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name]}</svg>`;
// Заголовок карточки: значок, название, описание под ним и необязательный элемент справа
const cardHead = (ico, title, desc = "", side = "") => `<div class="card-head">${icon(ico)}
  <div class="stack"><h3>${title}</h3>${desc ? `<span class="sub">${desc}</span>` : ""}</div>${side ? `<div class="side">${side}</div>` : ""}</div>`;
const $ = (sel) => document.querySelector(sel);

// Запросы к серверу

async function api(path, opts = {}) {
  const headers = opts.headers || {};
  if (state.token) headers.Authorization = "Bearer " + state.token;
  let resp;
  try { resp = await fetch(path, { ...opts, headers }); }
  catch (e) { throw new Error("Не удалось связаться с сервером расчётов. Проверьте, что он запущен."); }
  if (resp.status === 401 && path !== "/auth/login") {
    logout();
    throw new Error("Сессия истекла, войдите заново");
  }
  if (!resp.ok) {
    let msg = "Ошибка сервера (" + resp.status + ")";
    try { msg = (await resp.json()).detail || msg; } catch (e) { /* ответ не JSON */ }
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return opts.raw ? resp : resp.json();
}

function query(params) {
  const q = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => { if (v !== "" && v != null) q.set(k, v); });
  return q.toString();
}

// Скачивание файла с токеном: обычная ссылка не передаёт заголовок авторизации
async function download(runId, params) {
  const resp = await api(`/runs/${runId}/download?${query(params)}`, { raw: true });
  const url = URL.createObjectURL(await resp.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = `churn_run_${runId}${Object.values(params).some(Boolean) ? "_selected" : ""}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

// Дата и время для таблиц
const when = (iso) => {
  const d = new Date(iso);
  return d.toLocaleDateString("ru-RU") + " " + d.toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit" });
};

// Вход и выход

function logout() {
  ["token", "username", "role", "runId"].forEach((k) => localStorage.removeItem(k));
  Object.assign(state, { token: null, username: null, role: null, runId: null, run: null, model: null, file: null, recs: {} });
  location.hash = "#login";
  render();
}

function renderLogin() {
  view.innerHTML = `
  <div class="login-wrap"><div class="login">
    <div class="brand">
      <svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" rx="10" fill="#2DBE64"></rect><path d="M10 27 L17 19 L22 23 L30 13" stroke="#FFFFFF" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"></path><circle cx="30" cy="13" r="2.6" fill="#FFD508"></circle></svg>
      <div>Прогноз оттока клиентов</div>
    </div>
    <form id="login-form">
      <h1>Вход</h1>
      <div class="field"><label for="login">Логин</label><input class="input" id="login" autocomplete="username" required></div>
      <div class="field"><label for="pass">Пароль</label><input class="input" id="pass" type="password" autocomplete="current-password" required></div>
      <button class="btn" type="submit">Войти</button>
      <div class="error" id="login-error" role="alert"></div>
    </form>
  </div></div>`;

  $("#login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const body = new URLSearchParams({ username: $("#login").value, password: $("#pass").value });
    try {
      const res = await api("/auth/login", { method: "POST", body });
      state.token = res.access_token;
      state.username = res.username;
      state.role = res.role;
      localStorage.setItem("token", res.access_token);
      localStorage.setItem("username", res.username);
      localStorage.setItem("role", res.role);
      location.hash = "#" + startPage();
      render();
    } catch (err) {
      $("#login-error").textContent = err.message;
    }
  });
}

// Главная

async function renderMain() {
  view.innerHTML = `<div class="page">${uploadCard()}<div id="results" class="results"></div></div>`;
  bindUpload();
  if (!state.run && state.runId) {
    try { state.run = await api(`/runs/${state.runId}`); } catch (e) { state.runId = null; localStorage.removeItem("runId"); }
    if (state.run) $("#upload-check").innerHTML = checkLine(state.run);
  }
  if (state.run) renderResults();
}

function uploadCard() {
  const f = state.file;
  return `<section class="card">
    ${cardHead("upload", "Загрузка данных клиентов")}
    <div class="upload">
      <label class="drop ${f ? "has-file" : ""}" id="drop" for="file">
        ${f ? `<span class="file-ico">${icon("file")}</span>` : icon("file", 32)}
        <div class="stack" style="flex:1;min-width:0">
          <span class="drop-name">${f ? esc(f.name) : "Выберите или перетащите файл"}</span>
          <span class="sub">${f ? (f.size / 1024).toFixed(0) + " КБ · файл выбран" : "CSV или Excel с заказами клиентов"}</span>
        </div>
        <span class="btn ghost">${f ? "Заменить" : "Выбрать файл"}</span>
        ${f ? `<button class="icon-btn" id="file-clear" type="button" aria-label="Убрать файл" title="Убрать файл">${icon("close", 20).replace('class="ico"', 'class="ico" style="stroke:currentColor"')}</button>` : ""}
      </label>
      <input type="file" id="file" accept=".csv,.xlsx,.xls,.parquet" hidden>
      <button class="btn" id="run-btn" type="button" ${f ? "" : "disabled"}>Рассчитать прогноз</button>
    </div>
    <div class="error" id="upload-error" role="alert"></div>
    <div id="upload-check">${state.run ? checkLine(state.run) : ""}</div>
  </section>`;
}

// Строка «Файл принят» с итогами проверки данных
function checkLine(run) {
  const i = run.info;
  return `<div class="check"><svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="#1D7A42" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12l5 5 9-10"></path></svg>
    <span>${esc(run.meta ? run.meta.file_name : "Файл")}: принято ${fmtInt(i.orders)} заказов ${fmtInt(i.clients)} клиентов за период ${esc(i.date_min)} – ${esc(i.date_max)}${i.dropped > 0 ? ` (отброшено строк с ошибками: ${fmtInt(i.dropped)})` : ""}</span></div>`;
}

function bindUpload() {
  const input = $("#file"), drop = $("#drop");
  const choose = (file) => { if (file) { state.file = file; renderMain(); } };
  input.addEventListener("change", () => choose(input.files[0]));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); choose(e.dataTransfer.files[0]); });
  // Крестик убирает выбранный файл до расчёта, не открывая окно выбора файла
  const clear = $("#file-clear");
  if (clear) clear.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); state.file = null; renderMain(); });

  $("#run-btn").addEventListener("click", async () => {
    const btn = $("#run-btn");
    btn.disabled = true;
    btn.textContent = "Считаем…";
    const form = new FormData();
    form.append("file", state.file);
    try {
      const res = await api("/runs", { method: "POST", body: form });
      state.runId = String(res.run_id);
      localStorage.setItem("runId", state.runId);
      state.run = await api(`/runs/${state.runId}`);   // вместе со сведениями о запуске
      Object.assign(state, { file: null, page: 1, selected: null, filters: freshFilters() });
      renderMain();
    } catch (err) {
      $("#upload-error").textContent = (/Файл|строк|колонк|столбц/.test(err.message) ? "Файл не подходит: " : "Не удалось выполнить расчёт: ") + err.message;
      btn.disabled = false;
      btn.textContent = "Рассчитать прогноз";
    }
  });
}

// Свёртка сводки: по группам риска и признакам
function aggregate(summary) {
  const groups = { высокий: 0, средний: 0, низкий: 0 }, pivot = {};
  let clients = 0, proba = 0, loss = 0;
  summary.forEach((r) => {
    groups[r.risk_group] = (groups[r.risk_group] || 0) + r.clients;
    (pivot[r.reason] = pivot[r.reason] || {})[r.risk_group] = (pivot[r.reason]?.[r.risk_group] || 0) + r.clients;
    clients += r.clients; proba += r.proba_sum; loss += r.loss;
  });
  return { groups, pivot, clients, proba, loss };
}

function renderResults() {
  const run = state.run, agg = aggregate(run.summary), fc = run.forecast;
  const share = agg.clients ? agg.proba / agg.clients : 0;
  const groups = Object.fromEntries(Object.entries(agg.groups).map(([g, n]) => [g, { count: n, share: agg.clients ? n / agg.clients : 0 }]));
  const reasons = REASONS.filter((r) => agg.pivot[r]);
  const imp = run.importance || [];
  const kpi = (ico, cap, val, hero = false) => `<div class="kpi ${hero ? "hero" : ""}">${icon(ico, 22)}<span class="cap">${cap}</span><span class="val num">${val}</span></div>`;

  $("#results").innerHTML = `
  <section class="stack" style="gap:20px">
    <h2 class="section-title">${icon("results", 24)}Результаты</h2>
    <div class="main-grid">
      <div class="col-stack">
        <div class="kpi-row">
          ${kpi("churn", `Ожидаемый отток, ${esc(fc.label)}`, `${fmtInt(agg.proba)} ${plural(agg.proba, "клиент", "клиента", "клиентов")}<span class="pct">${fmtPct(share)}</span>`, true)}
          ${kpi("users", "Активных клиентов в расчёте", fmtInt(agg.clients))}
          ${kpi("wallet", "Потеря выручки в месяц", fmtMoney(agg.loss))}
        </div>
        <div class="card">${cardHead("trend", "Отток по месяцам и прогноз", "Доля активных клиентов, которые не вернулись в течение своего срока: 3 обычных интервала между заказами, но не меньше 21 и не больше 90 дней")}
          ${forecastChart(run.history, fc)}</div>
        <div class="card grow" id="segments"></div>
      </div>
      <div class="col-stack">
        <div class="card tint">${cardHead("pie", "Группы риска")}${riskStack(groups, agg.clients)}</div>
        <div class="card grow">
          ${cardHead("list", "Что сильнее всего влияет на отток")}
          ${imp.length ? impList(imp) : `<div class="empty">Нет данных: расчёт сделан в прошлой версии системы</div>`}
        </div>
      </div>
    </div>
  </section>

  <section class="card">
    ${cardHead("user", "Клиенты", "Нажмите на строку, чтобы увидеть объяснение по клиенту", `<button class="btn outline" id="dl-btn" type="button"><svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11"></path><path d="M7 10l5 5 5-5"></path><path d="M5 20h14"></path></svg>Скачать список (CSV)</button>`)}
    <div class="filters">
      <div class="field"><label for="f-group">Группа риска</label>
        <select class="select" id="f-group"><option value="">Все группы</option><option>высокий</option><option>средний</option><option>низкий</option></select></div>
      <div class="field"><label for="f-type" title="Новый: первый заказ не раньше 90 дней назад. Ценный: верхние 20 % активных клиентов по сумме покупок за 90 дней. Остальные: обычные.">Тип клиента</label>
        <select class="select" id="f-type"><option value="">Все типы</option><option value="новый">Новый</option><option value="ценный">Ценный</option><option value="обычный">Обычный</option></select></div>
      <div class="field"><label for="f-reason">Признак риска</label>
        <select class="select" id="f-reason"><option value="">Все признаки</option>${reasons.map((r) => `<option value="${esc(r)}">${esc(cap1(r))}</option>`).join("")}</select></div>
      <div class="field"><label for="f-q">Поиск по ID клиента</label><input class="input" id="f-q" type="search" placeholder="например, c000650"></div>
      <button class="btn ghost" id="f-reset" type="button">Сбросить</button>
    </div>
    <div id="clients"><div class="spinner">Загрузка…</div></div>
  </section>

  <section class="explain-wrap" id="explain" hidden></section>`;

  const f = state.filters;
  $("#f-group").value = f.risk_group;
  $("#f-type").value = f.client_type;
  $("#f-reason").value = f.reason;
  $("#f-q").value = f.q;
  const bind = (id, key) => $(id).addEventListener("change", (e) => { state.filters[key] = e.target.value; state.page = 1; loadClients(); });
  bind("#f-group", "risk_group"); bind("#f-type", "client_type"); bind("#f-reason", "reason");
  let timer;
  $("#f-q").addEventListener("input", (e) => {
    clearTimeout(timer);
    timer = setTimeout(() => { state.filters.q = e.target.value.trim(); state.page = 1; loadClients(); }, 300);
  });
  $("#dl-btn").addEventListener("click", () => download(state.runId, state.filters).catch((e) => alertBox(e.message)));
  $("#f-reset").addEventListener("click", () => {
    clearTimeout(timer);
    state.filters = freshFilters();
    state.page = 1;
    ["#f-group", "#f-type", "#f-reason", "#f-q"].forEach((id) => { $(id).value = ""; });
    loadClients();
  });

  renderSegments();
  loadClients();
}

function alertBox(msg) {
  $("#clients").insertAdjacentHTML("afterbegin", `<div class="error" role="alert">${esc(msg)}</div>`);
}

const riskClass = { высокий: "high", средний: "medium", низкий: "low" };

async function loadClients() {
  const box = $("#clients");
  let data;
  try {
    data = await api(`/runs/${state.runId}/clients?${query({ ...state.filters, page: state.page, page_size: state.pageSize })}`);
  } catch (e) { box.innerHTML = `<div class="error">${esc(e.message)}</div>`; return; }

  const pages = Math.max(1, Math.ceil(data.total / state.pageSize));
  if (!data.rows.length) { box.innerHTML = `<div class="empty">Клиентов с такими условиями нет</div>`; return; }

  box.innerHTML = `<div class="table-box"><table class="nowrap">
    <thead><tr><th scope="col">ID клиента</th><th scope="col">Вероятность оттока</th><th scope="col">Группа</th><th scope="col">Тип клиента</th><th scope="col">Основной признак риска</th></tr></thead>
    <tbody>${data.rows.map((r) => {
      const id = String(r["ID клиента"]), p = r["Вероятность оттока, %"] / 100, g = String(r["Группа риска"]).toLowerCase();
      return `<tr class="click ${id === state.selected ? "selected" : ""}" data-id="${esc(id)}" tabindex="0">
      <td class="num"><b style="font-weight:500">${esc(id)}</b></td>
      <td><div class="pbar"><div class="track"><div class="fill" style="width:${p * 100}%;background:${COLORS[g]}"></div></div><b class="num">${fmtProb(p)}</b></div></td>
      <td><span class="badge ${riskClass[g]}">${esc(g)}</span></td>
      <td>${esc(r["Тип клиента"])}</td><td>${esc(r["Основной признак риска"])}</td></tr>`;
    }).join("")}</tbody></table></div>
    <div class="pager"><span>${fmtInt((state.page - 1) * state.pageSize + 1)}–${fmtInt(Math.min(state.page * state.pageSize, data.total))} из ${fmtInt(data.total)}</span>
      <div class="pages">${pagerButtons(pages)}</div></div>`;

  box.querySelectorAll("tr.click").forEach((tr) => {
    const open = () => showExplain(tr.dataset.id);
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
  });
  box.querySelectorAll(".pages button[data-p]").forEach((b) => b.addEventListener("click", () => { state.page = Number(b.dataset.p); loadClients(); }));

  if (!state.selected) showExplain(String(data.rows[0]["ID клиента"]), false);
}

// Кнопки страниц: первая, последняя и соседние с текущей
function pagerButtons(pages) {
  const p = state.page;
  const nums = [...new Set([1, p - 1, p, p + 1, pages])].filter((n) => n >= 1 && n <= pages).sort((a, b) => a - b);
  let html = `<button type="button" aria-label="Предыдущая страница" data-p="${p - 1}" ${p === 1 ? "disabled" : ""}>‹</button>`;
  nums.forEach((n, i) => {
    if (i && n - nums[i - 1] > 1) html += `<button type="button" disabled>…</button>`;
    html += `<button type="button" data-p="${n}" class="${n === p ? "cur" : ""}">${n}</button>`;
  });
  return html + `<button type="button" aria-label="Следующая страница" data-p="${p + 1}" ${p === pages ? "disabled" : ""}>›</button>`;
}

// Вклады признаков для каскада: пять самых сильных, остальные сводятся в одну строку
function explainItems(e, top = 5) {
  let items = e.items.map((it) => {
    const i = it.name.lastIndexOf(": ");
    return { text: i >= 0 ? `${it.name.slice(0, i)} = ${it.name.slice(i + 2)}` : it.name, pp: it.delta * 100 };
  });
  if (Math.abs(e.other) >= 0.0005) items.push({ text: "Поправка калибровки", pp: e.other * 100 });
  items.sort((a, b) => Math.abs(b.pp) - Math.abs(a.pp));
  if (items.length > top) {
    const rest = items.slice(top);
    items = items.slice(0, top);
    items.push({ text: `Ещё ${rest.length} ${plural(rest.length, "признак", "признака", "признаков")}`, pp: rest.reduce((s, r) => s + r.pp, 0) });
  }
  return items;
}

// Блок рекомендации. В ВкусВилле до трёх действий выбирает код, а тексты «как сделать» пишет GigaChat
function recBlock(e, id) {
  const g = e.risk_group, rec = state.recs[`${state.runId}:${id}`];
  let body = "";
  if (rec && rec.actions && rec.actions.length) {
    const det = rec.details || [];
    const paras = rec.actions.map((a, i) => `<p><b>${esc(String(a).replace(/[.\s]+$/, ""))}.</b>${det[i] ? " " + esc(det[i]) : ""}</p>`).join("");
    const comment = rec.comment ? `<p>${esc(rec.comment)}</p>` : "";
    const src = rec.source === "llm" ? `<span class="src">Сформировано GigaChat</span>` : "";
    body = `<div class="rec"><span class="sub">Рекомендуемые действия</span>${paras}${comment}${src}</div>`;
  } else if (!e.llm || g === "низкий") {
    body = `<div class="action"><span class="sub">Рекомендуемое действие</span><span>${esc(e.action || "Действий не требуется")}</span></div>`;
  }
  const canAsk = g !== "низкий" && e.llm;
  const btn = canAsk ? `<button class="btn" id="rec-btn" type="button">${rec ? "Сформировать заново" : "Сформировать рекомендации"}</button>` : "";
  const notice = rec && rec.notice ? `<div class="notice">Показаны рекомендации по правилам: ${esc(rec.notice)}</div>` : "";
  return `${body}${btn}${notice}<div class="error" id="rec-err" role="alert"></div>`;
}

function bindRec(e, id) {
  const btn = $("#rec-btn");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    btn.disabled = true; btn.textContent = "Запрос к GigaChat…";
    try {
      state.recs[`${state.runId}:${id}`] = await api(`/runs/${state.runId}/clients/${encodeURIComponent(id)}/recommendation`, { method: "POST" });
      $("#rec-box").innerHTML = recBlock(e, id);
      bindRec(e, id);
    } catch (err) { btn.disabled = false; btn.textContent = "Сформировать рекомендации"; $("#rec-err").textContent = "Не удалось получить рекомендации: " + err.message; }
  });
}

async function showExplain(id, scroll = true) {
  state.selected = id;
  document.querySelectorAll("#clients tr.click").forEach((tr) => tr.classList.toggle("selected", tr.dataset.id === id));
  const box = $("#explain");
  let e;
  try { e = await api(`/runs/${state.runId}/clients/${encodeURIComponent(id)}/explain`); } catch (err) { return; }
  box.hidden = false;
  const fact = (ico, cap, val) => `<div class="fact">${icon(ico, 20)}<div class="stack" style="gap:2px"><span class="sub">${cap}</span><b>${val}</b></div></div>`;
  box.innerHTML = `
    <div class="card">
      ${cardHead("search", `Почему клиент ${esc(id)} в группе риска`, "Каждый признак сдвигает прогноз от среднего клиента к итогу (SHAP, процентные пункты)")}
      ${waterfall(explainItems(e), e.base, e.total)}
      <div class="legend"><span><span class="dot" style="background:${COLORS.высокий}"></span>повышает риск</span><span><span class="dot" style="background:${COLORS.минус}"></span>снижает риск</span></div>
    </div>
    <div class="card facts">
      <div class="head-line" style="align-items:flex-start"><div class="stack" style="gap:2px"><span class="sub">Вероятность оттока</span><span class="prob num">${fmtProb(e.total)}</span></div>
        <span class="badge ${riskClass[e.risk_group]}">${esc(e.risk_group)} риск</span></div>
      <div class="divider"></div>${fact("star", "Главный признак риска", esc(cap1(e.reason)))}
      ${e.client_type ? `<div class="divider"></div>${fact("gem", "Тип клиента", esc(cap1(e.client_type)))}` : ""}
      ${e.sum_recent != null ? `<div class="divider"></div>${fact("wallet", `Траты за ${e.window || 90} дней`, fmtInt(e.sum_recent) + " ₽")}` : ""}
      <div id="rec-box" class="stack" style="gap:12px">${recBlock(e, id)}</div>
    </div>`;
  bindRec(e, id);
  if (scroll) box.scrollIntoView({ behavior: "smooth", block: "start" });
}

// Средняя вероятность оттока по сегментам с переключателем разреза
function renderSegments() {
  const a = state.run.analysis;
  if (!a) { $("#segments").hidden = true; return; }
  const agg = aggregate(state.run.summary), avg = agg.clients ? agg.proba / agg.clients : 0;
  const seg = a.segments[Math.min(state.cut, a.segments.length - 1)];
  // Запас сверху, чтобы подпись над самым высоким столбиком не обрезалась
  const max = Math.max(...seg.rows.map((r) => r.mean_p), avg) * 1.2;
  $("#segments").innerHTML = `
    ${cardHead("segments", "Отток по сегментам", "", `<div class="tabs" role="group" aria-label="Разрез">${a.segments.map((s, i) => `<button type="button" data-i="${i}" aria-pressed="${i === state.cut}" class="${i === state.cut ? "on" : ""}">${esc(s.name)}</button>`).join("")}</div>`)}
    ${columnChart(seg.rows.map((r) => ({ label: r.label, note: fmtInt(r.count) + " кл.", value: r.mean_p, color: r.mean_p > avg ? COLORS.высокий : "#9AE894", text: fmtPct(r.mean_p) })), max, { line: avg })}
    <div class="legend"><span><span style="width:18px;border-top:2px dashed #8A948D"></span>среднее ${fmtPct(avg)}</span></div>`;
  $("#segments").querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => { state.cut = Number(b.dataset.i); renderSegments(); }));
}

// О модели

const MODEL_NAMES = { CatBoost: "CatBoost", RandomForest: "Random Forest", LogisticRegression: "Logistic Regression" };
const METRIC_HINTS = {
  "PR-AUC": "Как точно модель находит уходящих",
  "ROC-AUC": "Как хорошо модель отличает уходящих от остальных",
  "Precision": "Сколько из отмеченных моделью ушли на самом деле",
  "Recall": "Какую часть ушедших модель нашла",
};

// Название колонки со значком i: пояснение появляется при наведении или по Tab
const metricTh = (name, right = false) => `<th scope="col">${name}
  <span class="hint ${right ? "right" : ""}" tabindex="0" aria-label="${esc(METRIC_HINTS[name])}">i<span class="tip" aria-hidden="true">${esc(METRIC_HINTS[name])}</span></span></th>`;

async function renderModel() {
  view.innerHTML = `<div class="page"><div class="spinner">Загрузка…</div></div>`;
  if (!state.model) {
    try { state.model = await api("/model"); }
    catch (e) { view.innerHTML = `<div class="page"><div class="card error">${esc(e.message)}</div></div>`; return; }
  }
  const m = state.model;
  const cur = m.models.find((x) => x.used) || m.models[0];
  const k = cur.metrics, cm = cur.confusion;
  const calib = m.calibration.map((p) => [p.predicted, p.actual]);
  const pct0 = (x) => Math.round(x * 100) + " %";

  view.innerHTML = `<div class="page">
    <div class="stack" style="gap:4px"><h1 style="font-size:24px">О модели</h1>
      <span class="sub">Действующая модель: <b>${MODEL_NAMES[cur.key] || cur.title}</b></span></div>

    <div class="stack" style="gap:4px"><h2 style="font-size:18px">Сравнение моделей</h2><span class="sub">Тестовая выборка. Выбрана модель с лучшим PR-AUC на проверочной выборке</span></div>
    <section class="card">
      <div class="table-box"><table>
        <thead><tr><th scope="col">Модель</th>${metricTh("PR-AUC")}${metricTh("ROC-AUC")}${metricTh("Precision", true)}${metricTh("Recall", true)}</tr></thead>
        <tbody>${m.models.map((r) => `<tr class="${r.used ? "selected" : ""}">
          <td><b>${MODEL_NAMES[r.key] || r.title}</b> ${r.used ? `<span class="badge ok">используется</span>` : ""}</td>
          <td class="num"><b>${fmt2(r.metrics.pr_auc)}</b></td><td class="num">${fmt2(r.metrics.roc_auc)}</td>
          <td class="num">${pct0(r.metrics.precision)}</td><td class="num">${pct0(r.metrics.recall)}</td></tr>`).join("")}</tbody></table></div>
    </section>

    <div class="stack" style="gap:4px"><h2 style="font-size:18px">Оценка выбранной модели</h2><span class="sub">Тестовая выборка</span></div>
    <section class="row">
      <div style="flex:1 1 380px;min-width:0;display:flex;flex-direction:column;gap:16px">
      <div class="kpis" style="grid-template-columns:repeat(4, minmax(0, 1fr));gap:12px">
        <div class="kpi" style="padding:12px 14px;gap:2px"><span class="cap sub">PR-AUC</span><span class="val" style="font-size:22px">${fmt2(k.pr_auc)}</span></div>
        <div class="kpi" style="padding:12px 14px;gap:2px"><span class="cap sub">ROC-AUC</span><span class="val" style="font-size:22px">${fmt2(k.roc_auc)}</span></div>
        <div class="kpi" style="padding:12px 14px;gap:2px"><span class="cap sub">Precision</span><span class="val" style="font-size:22px">${pct0(k.precision)}</span></div>
        <div class="kpi" style="padding:12px 14px;gap:2px"><span class="cap sub">Recall</span><span class="val" style="font-size:22px">${pct0(k.recall)}</span></div>
      </div>
      <div class="card tight" style="flex:1;display:flex;flex-direction:column">
        <div class="stack" style="gap:4px"><h3>Как часто модель ошибается</h3><span class="sub">Порог ${fmt2(cm.threshold)}</span></div>
        <div class="cm" style="margin:auto 0"><span></span><span class="sub" style="text-align:center">Прогноз: уйдёт</span><span class="sub" style="text-align:center">Прогноз: останется</span>
          <span class="sub" style="display:flex;align-items:center">Ушёл</span>
          <div class="c" style="background:#1D7A42;color:#fff"><b>${fmtInt(cm.tp)}</b>найдены</div>
          <div class="c" style="background:#FBDDE6;color:#B50F3D"><b>${fmtInt(cm.fn)}</b>пропущены</div>
          <span class="sub" style="display:flex;align-items:center">Остался</span>
          <div class="c" style="background:#FFF3B8;color:#6B5A00"><b>${fmtInt(cm.fp)}</b>лишний контакт</div>
          <div class="c" style="background:#DDF5E5;color:#1D7A42"><b>${fmtInt(cm.tn)}</b>верно</div></div></div>
      </div>
      <div class="card tight" style="flex:1 1 380px;min-width:0"><h3>Можно ли верить процентам</h3>
        ${curveChart([{ points: calib, color: COLORS.основной, width: 2.5, dots: true }], { x: "Прогноз модели", y: "Фактически ушли", diag: true, title: "Калибровочная кривая" })}
        <span class="sub">Чем ближе точки к диагонали, тем точнее проценты</span></div>
    </section>
  </div>`;
}

// История

const ROLE_NAMES = { admin: "Администратор", analyst: "Аналитик", manager: "Менеджер" };

// Статус публикации в таблице истории
function statusCell(r) {
  if (!r.published) return `<span class="badge no">черновик</span>`;
  return `<div class="stack" style="gap:2px"><span class="badge ok" style="align-self:flex-start">опубликован</span>
    <span class="sub" style="font-size:12px">${esc(r.published_by)}, ${esc(r.published_at)}</span></div>`;
}

function historyActions(r) {
  const pub = r.can_publish
    ? `<button type="button" class="link-btn" data-pub="${r.id}" data-on="${r.published ? 0 : 1}">${r.published ? "Снять с публикации" : "Опубликовать"}</button>` : "";
  return `<div class="row-actions">
    <button type="button" class="link-btn" data-open="${r.id}">Открыть</button><button type="button" class="link-btn" data-csv="${r.id}">CSV</button>${pub}</div>`;
}

async function renderHistory() {
  view.innerHTML = `<div class="page"><div class="spinner">Загрузка…</div></div>`;
  let runs;
  try { runs = await api("/runs"); } catch (e) { view.innerHTML = `<div class="page"><div class="card error">${esc(e.message)}</div></div>`; return; }
  const manager = state.role === "manager";
  const high = (r) => `${fmtInt(r.n_high)} (${fmtPct(r.n_clients ? r.n_high / r.n_clients : 0)})`;
  const churn = (r) => (r.expected_churn != null ? fmtInt(r.expected_churn) : "—");

  // Менеджер видит только опубликованные запуски, поэтому колонок меньше
  const head = manager
    ? `<th scope="col">№</th><th scope="col">Опубликован</th><th scope="col">Файл</th><th scope="col">Клиентов</th><th scope="col">Высокий риск</th><th scope="col">Ожидаемый отток</th><th scope="col">Опубликовал</th><th scope="col"><span hidden>Действия</span></th>`
    : `<th scope="col">№</th><th scope="col">Дата и время</th><th scope="col">Файл</th><th scope="col">Модель</th><th scope="col">Клиентов</th><th scope="col">Высокий риск</th><th scope="col">Ожидаемый отток</th><th scope="col">Пользователь</th><th scope="col">Статус</th><th scope="col"><span hidden>Действия</span></th>`;
  const row = (r) => manager
    ? `<tr><td><b>${r.id}</b></td><td class="num">${esc(r.published_at)}</td><td class="sub">${esc(r.file_name)}</td>
        <td class="num">${fmtInt(r.n_clients)}</td><td class="num">${high(r)}</td><td class="num">${churn(r)}</td>
        <td>${esc(r.published_by)}</td><td>${historyActions(r)}</td></tr>`
    : `<tr><td><b>${r.id}</b></td><td class="num">${when(r.created_at)}</td>
        <td class="sub">${esc(r.file_name)}</td>
        <td>${esc(MODEL_NAMES[r.model_name] || r.model_name || "—")}</td>
        <td class="num">${fmtInt(r.n_clients)}</td><td class="num">${high(r)}</td><td class="num">${churn(r)}</td>
        <td class="sub">${esc(r.username)}</td><td>${statusCell(r)}</td><td>${historyActions(r)}</td></tr>`;

  view.innerHTML = `<div class="page">
    <div class="stack"><h1 style="font-size:24px">${manager ? "Опубликованные результаты" : "История прогнозов"}</h1></div>
    <div class="error" id="hist-error" role="alert"></div>
    <section class="card" style="padding:8px">${runs.length ? `<div class="table-box" style="border:none"><table>
      <thead><tr>${head}</tr></thead><tbody>${runs.map(row).join("")}</tbody></table></div>`
      : `<div class="empty">${manager ? "Опубликованных результатов пока нет" : "Прогнозов пока нет"}</div>`}</section></div>`;

  view.querySelectorAll("[data-open]").forEach((b) => b.addEventListener("click", () => {
    Object.assign(state, { runId: b.dataset.open, run: null, page: 1, selected: null, filters: freshFilters() });
    localStorage.setItem("runId", state.runId);
    location.hash = manager ? "#run" : "#main";
  }));
  view.querySelectorAll("[data-csv]").forEach((b) => b.addEventListener("click", () => download(b.dataset.csv, {}).catch((e) => { $("#hist-error").textContent = e.message; })));
  view.querySelectorAll("[data-pub]").forEach((b) => b.addEventListener("click", async () => {
    b.disabled = true;
    try {
      await api(`/runs/${b.dataset.pub}/${b.dataset.on === "1" ? "publish" : "unpublish"}`, { method: "POST" });
      renderHistory();
    } catch (e) { $("#hist-error").textContent = e.message; b.disabled = false; }
  }));
}

// Опубликованный прогноз (для менеджера)

async function renderRun() {
  if (!state.runId) { location.hash = "#history"; return; }
  view.innerHTML = `<div class="page"><div class="spinner">Загрузка…</div></div>`;
  try { state.run = await api(`/runs/${state.runId}`); } catch (e) {
    view.innerHTML = `<div class="page"><div class="card error">${esc(e.message)}</div></div>`; return;
  }
  const i = state.run.meta;
  view.innerHTML = `<div class="page">
    <section class="card tight"><div class="head-line">
      <div class="stack"><h1 style="font-size:22px">Прогноз № ${i.id}</h1>
        <span class="sub">${esc(i.file_name)} · расчёт ${when(i.created_at)} · опубликовал ${esc(i.published_by || "—")}, ${esc(i.published_at || "")}</span></div>
      <a href="#history" class="link-btn">← К списку результатов</a></div></section>
    <div id="results" class="results"></div></div>`;
  renderResults();
}

// Пользователи (только администратор)

const roleOptions = (sel) => Object.entries(ROLE_NAMES).map(([k, v]) => `<option value="${k}" ${k === sel ? "selected" : ""}>${v}</option>`).join("");

async function renderUsers() {
  view.innerHTML = `<div class="page"><div class="spinner">Загрузка…</div></div>`;
  let users;
  try { users = await api("/users"); } catch (e) { view.innerHTML = `<div class="page"><div class="card error">${esc(e.message)}</div></div>`; return; }

  view.innerHTML = `<div class="page">
    <h1 style="font-size:24px">Пользователи</h1>

    <section class="card">
      <h2 style="font-size:18px">Новый пользователь</h2>
      <form id="new-user" class="filters">
        <div class="field"><label for="nu-login">Логин</label><input class="input" id="nu-login" required autocomplete="off"></div>
        <div class="field"><label for="nu-pass">Пароль (не короче 8 символов)</label><input class="input" id="nu-pass" type="password" required autocomplete="new-password"></div>
        <div class="field"><label for="nu-role">Роль</label><select class="select" id="nu-role">${roleOptions("analyst")}</select></div>
        <button class="btn" type="submit">Создать</button>
      </form>
      <div class="error" id="nu-error" role="alert"></div>
    </section>

    <section class="card" style="padding:8px"><div class="table-box" style="border:none"><table>
      <thead><tr><th scope="col">Логин</th><th scope="col">Роль</th><th scope="col">Статус</th><th scope="col">Создан</th><th scope="col"><span hidden>Действия</span></th></tr></thead>
      <tbody>${users.map((u) => {
        const me = u.username === state.username;
        return `<tr><td><b>${esc(u.username)}</b>${me ? ` <span class="sub">(вы)</span>` : ""}</td>
        <td><select class="select" data-role="${u.id}" ${me ? "disabled" : ""} aria-label="Роль ${esc(u.username)}">${roleOptions(u.role)}</select></td>
        <td><span class="badge ${u.is_active ? "ok" : "no"}">${u.is_active ? "активен" : "отключён"}</span></td>
        <td class="num">${esc(u.created_at)}</td>
        <td>${me ? "" : `<button type="button" class="link-btn" data-active="${u.id}" data-on="${u.is_active ? 0 : 1}">${u.is_active ? "Отключить" : "Включить"}</button>`}</td></tr>`;
      }).join("")}</tbody></table></div>
      <div class="error" id="users-error" role="alert" style="padding:0 12px"></div></section>

    <section class="card">
      <h2 style="font-size:18px">Смена пароля</h2>
      <form id="new-pass" class="filters">
        <div class="field"><label for="np-user">Пользователь</label><select class="select" id="np-user">${users.map((u) => `<option value="${u.id}">${esc(u.username)}</option>`).join("")}</select></div>
        <div class="field"><label for="np-pass">Новый пароль</label><input class="input" id="np-pass" type="password" required autocomplete="new-password"></div>
        <button class="btn outline" type="submit">Сменить пароль</button>
      </form>
      <div class="error" id="np-msg" role="alert"></div>
    </section>
  </div>`;

  const patch = (id, body) => api(`/users/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

  $("#new-user").addEventListener("submit", async (e) => {
    e.preventDefault();
    const body = { username: $("#nu-login").value.trim(), password: $("#nu-pass").value, role: $("#nu-role").value };
    try {
      await api("/users", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      renderUsers();
    } catch (err) { $("#nu-error").textContent = err.message; }
  });
  view.querySelectorAll("[data-role]").forEach((sel) => sel.addEventListener("change", async () => {
    try { await patch(sel.dataset.role, { role: sel.value }); renderUsers(); } catch (err) { $("#users-error").textContent = err.message; }
  }));
  view.querySelectorAll("[data-active]").forEach((b) => b.addEventListener("click", async () => {
    try { await patch(b.dataset.active, { is_active: b.dataset.on === "1" }); renderUsers(); } catch (err) { $("#users-error").textContent = err.message; }
  }));
  $("#new-pass").addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = $("#np-msg");
    try {
      await patch($("#np-user").value, { password: $("#np-pass").value });
      $("#np-pass").value = "";
      msg.style.color = "var(--ok)";
      msg.textContent = "Пароль изменён";
    } catch (err) { msg.style.color = ""; msg.textContent = err.message; }
  });
}

// Переходы между страницами

// Какие страницы доступны каждой роли. Первая в списке открывается после входа
const PAGES = {
  admin: ["main", "model", "history", "users"],
  analyst: ["main", "model", "history"],
  manager: ["history", "run"],
};
const startPage = () => (PAGES[state.role] || ["main"])[0];

async function render() {
  const logged = Boolean(state.token);
  $("#topbar").hidden = !logged;
  if (!logged) return renderLogin();

  // Старый вход без сохранённой роли: узнаём её у сервера
  if (!state.role) {
    try { state.role = (await api("/auth/me")).role; localStorage.setItem("role", state.role); } catch (e) { return; }
  }
  const page = (location.hash || "#" + startPage()).slice(1);
  if (!PAGES[state.role].includes(page)) { location.hash = "#" + startPage(); return; }

  $("#username").textContent = state.username || "";
  $("#userrole").textContent = ROLE_NAMES[state.role] || "";
  document.querySelectorAll(".nav a").forEach((a) => {
    a.hidden = !a.dataset.roles.split(" ").includes(state.role);
    a.classList.toggle("active", a.dataset.page === page || (page === "run" && a.dataset.page === "history"));
  });
  if (page === "model") return renderModel();
  if (page === "history") return renderHistory();
  if (page === "users") return renderUsers();
  if (page === "run") return renderRun();
  return renderMain();
}

$("#logout").addEventListener("click", logout);
window.addEventListener("hashchange", render);
render();

// Градиент шапки таблицы идёт одной полосой через все ячейки, а не заново в каждой
function gradHeads() {
  document.querySelectorAll("thead").forEach((h) => {
    const row = h.querySelector("tr"); if (!row) return;
    const w = row.offsetWidth;
    h.querySelectorAll("th").forEach((th) => { th.style.backgroundSize = `${w}px 100%`; th.style.backgroundPosition = `${-th.offsetLeft}px 0`; });
  });
}
new MutationObserver(() => requestAnimationFrame(gradHeads)).observe(document.getElementById("view"), { childList: true, subtree: true });
window.addEventListener("resize", gradHeads);
