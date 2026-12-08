// Графики без внешних библиотек: полосы, столбики, круговая диаграмма, кривые, прогноз по месяцам

const COLORS = {
  высокий: "#D7144B", средний: "#FFD508", низкий: "#2DBE64",
  // Основной цвет, светлый цвет второстепенных полос и цвет «снижает риск»
  основной: "#2DBE64", светлый: "#BFE9CC", минус: "#54B3FF",
};

// Защита от вставки HTML из данных
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

const nf = new Intl.NumberFormat("ru-RU");
const fmtInt = (x) => nf.format(Math.round(x));
const fmtPct = (x, d = 1) => (x * 100).toFixed(d).replace(".", ",") + " %";
// Вероятность клиента: не показываем «100 %» и «0 %», модель не бывает уверена полностью
const fmtProb = (p) => Math.min(99, Math.max(1, Math.round(p * 100))) + " %";
const fmt2 = (x) => x.toFixed(2).replace(".", ",");
const fmt1 = (x) => x.toFixed(1).replace(".", ",");
// Суммы в рублях
const fmtMoney = (x) => (x >= 1e6 ? "≈ " + (x / 1e6).toFixed(1).replace(".", ",") + " млн ₽" : x >= 1e3 ? "≈ " + fmtInt(x / 1e3) + " тыс. ₽" : "≈ " + fmtInt(x) + " ₽");
function plural(n, one, few, many) {
  n = Math.abs(Math.round(n));
  if (n % 10 === 1 && n % 100 !== 11) return one;
  if (n % 10 >= 2 && n % 10 <= 4 && !(n % 100 >= 12 && n % 100 <= 14)) return few;
  return many;
}

// Круговая диаграмма групп риска
function donutChart(groups, total) {
  let acc = 0;
  const parts = ["высокий", "средний", "низкий"].map((g) => {
    const from = acc * 100;
    acc += groups[g].share;
    // Тонкий белый промежуток между частями кольца
    return `${COLORS[g]} ${from}% ${Math.max(from, acc * 100 - 0.6)}%, #fff ${Math.max(from, acc * 100 - 0.6)}% ${acc * 100}%`;
  });
  const label = ["высокий", "средний", "низкий"].map((g) => `${g} ${fmtPct(groups[g].share)}`).join(", ");
  return `<div class="donut" role="img" aria-label="Группы риска: ${label}" style="background: conic-gradient(${parts.join(",")})">
    <div class="donut-hole"><b class="num">${fmtInt(total)}</b><span class="sub">клиентов</span></div></div>`;
}

// Горизонтальные полосы. rows: [{label, value, color, text, strong}], strong выделяет строку жирным, max соответствует всей ширине, round даёт тонкую полосу на светлой дорожке
function barChart(rows, max, opts = {}) {
  const line = opts.line != null ? `<div style="position:absolute;top:-3px;bottom:-3px;left:${(opts.line / max) * 100}%;border-left:2px dashed #7C847F"></div>` : "";
  return `<div class="bars">${rows.map((r) => `
    <div class="bar-row${r.strong ? " strong" : ""}">
      <div class="stack"><span>${esc(r.label)}</span>${r.note ? `<span class="sub">${esc(r.note)}</span>` : ""}</div>
      <div class="bar-track${opts.round ? " round" : ""}" style="height:${opts.height || 16}px;${opts.bg ? "background:#EEF2EF;border-radius:4px" : ""}">
        <div class="bar-fill" style="width:${Math.max(0, (r.value / max) * 100)}%;background:${r.color}"></div>${line}
      </div>
      <span class="bar-val">${esc(r.text)}</span>
    </div>`).join("")}</div>`;
}

// Вертикальные столбики для упорядоченных групп. rows: [{label, note, value, color, text}]
function columnChart(rows, max, opts = {}) {
  const line = opts.line != null ? `<div class="col-line" style="bottom:${(opts.line / max) * 100}%"></div>` : "";
  return `<div class="cols" style="--n:${rows.length}">
    <div class="col-plot">${rows.map((r) => `
      <div class="col"><span class="col-val">${esc(r.text)}</span><div class="col-fill" style="height:${Math.max(0, (r.value / max) * 100)}%;background:${r.color}"></div></div>`).join("")}${line}
    </div>
    <div class="col-labels">${rows.map((r) => `<div class="stack"><span>${esc(r.label)}</span>${r.note ? `<span class="sub">${esc(r.note)}</span>` : ""}</div>`).join("")}</div>
  </div>`;
}

// Линейный график в квадрате 0..1 (калибровочная кривая).
// series: [{points: [[x, y], ...], color, width}], diag — пунктир по диагонали, base — пунктир на уровне y
function curveChart(series, opts) {
  const X = (x) => 30 + x * 260, Y = (y) => 180 - y * 160;
  const path = (pts) => pts.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(" ");
  const extra = (opts.diag ? `<line x1="30" y1="180" x2="290" y2="20" stroke="#B8C2BB" stroke-dasharray="4 4"/>` : "")
    + (opts.base != null ? `<line x1="30" y1="${Y(opts.base)}" x2="290" y2="${Y(opts.base)}" stroke="#B8C2BB" stroke-dasharray="4 4"/>` : "");
  const lines = series.map((s) => `<polyline points="${path(s.points)}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}"/>`
    + (s.dots ? s.points.map(([x, y]) => `<circle cx="${X(x)}" cy="${Y(y)}" r="3.5" fill="${s.color}"/>`).join("") : "")).join("");
  // Подписи осей: 0 и 1 у делений, название оси отдельно
  return `<svg viewBox="0 0 310 214" role="img" aria-label="${esc(opts.title)}" class="chart">
    <line x1="30" y1="180" x2="290" y2="180" stroke="#D5DDD7"/><line x1="30" y1="20" x2="30" y2="180" stroke="#D5DDD7"/>
    ${extra}${lines}
    <text x="30" y="192" font-size="9" fill="#7C847F" text-anchor="middle">0</text><text x="290" y="192" font-size="9" fill="#7C847F" text-anchor="middle">1</text>
    <text x="24" y="183" font-size="9" fill="#7C847F" text-anchor="end">0</text><text x="24" y="23" font-size="9" fill="#7C847F" text-anchor="end">1</text>
    <text x="160" y="208" font-size="10" fill="#7C847F" text-anchor="middle">${esc(opts.x)}</text>
    <text x="30" y="12" font-size="10" fill="#7C847F">${esc(opts.y)}</text></svg>`;
}

// Каскад SHAP: от среднего клиента к прогнозу, каждая полоса начинается там, где закончилась предыдущая.
// items: [{text, pp}] по убыванию влияния, pp в процентных пунктах; base и prob в долях
function waterfall(items, base, prob) {
  const W = 740, L = 250, R = 670, top = 34, H = 26, G = 32, n = items.length;
  // Концы полос считаем снизу вверх: нижняя полоса стартует от среднего клиента
  let s = base * 100;
  const ends = [];
  for (let k = n - 1; k >= 0; k--) { const a = s; s += items[k].pp; ends[k] = [a, s]; }
  const all = ends.flat().concat(base * 100, prob * 100);
  const step = Math.max(...all) - Math.min(...all) > 50 ? 25 : 10;
  const lo = Math.max(0, Math.floor((Math.min(...all) - 3) / step) * step);
  const hi = Math.min(100, Math.ceil((Math.max(...all) + 3) / step) * step);
  const x = (p) => L + ((p - lo) / (hi - lo)) * (R - L);
  const bottom = top + n * G;
  let o = "";
  for (let t = lo; t <= hi; t += step) {
    o += `<line x1="${x(t)}" y1="${top - 8}" x2="${x(t)}" y2="${bottom}" stroke="#EEF0F4"/>`
      + `<text x="${x(t)}" y="${bottom + 18}" font-size="12" text-anchor="middle" fill="#7C847F">${t} %</text>`;
  }
  // Точка отсчёта внизу и итог сверху
  o += `<line x1="${x(base * 100)}" y1="${top - 8}" x2="${x(base * 100)}" y2="${bottom + 4}" stroke="#7C847F" stroke-dasharray="3 3"/>`
    + `<text x="${x(base * 100)}" y="${bottom + 36}" font-size="13" text-anchor="middle" fill="#7C847F">средний клиент ${Math.round(base * 100)} %</text>`
    + `<line x1="${x(prob * 100)}" y1="${top - 14}" x2="${x(prob * 100)}" y2="${top + H}" stroke="#7C847F" stroke-dasharray="3 3"/>`
    + `<text x="${x(prob * 100)}" y="${top - 18}" font-size="14" font-weight="600" text-anchor="${x(prob * 100) > R - 50 ? "end" : x(prob * 100) < L + 50 ? "start" : "middle"}" fill="#333333">прогноз ${fmtProb(prob)}</text>`;
  items.forEach((it, k) => {
    const y = top + k * G, [a, b] = ends[k];
    const l = x(Math.min(a, b)), r = x(Math.max(a, b)), w = r - l, tip = Math.min(7, w);
    const col = it.pp >= 0 ? COLORS.высокий : COLORS.минус;
    // Длинное название переносим на две строки по пробелу ближе к середине, иначе оно уходит за левый край
    let lines = [it.text];
    if (it.text.length > 30) {
      const mid = it.text.length / 2;
      let cut = -1;
      [...it.text].forEach((ch, i) => { if (ch === " " && (cut < 0 || Math.abs(i - mid) < Math.abs(cut - mid))) cut = i; });
      if (cut > 0) lines = [it.text.slice(0, cut), it.text.slice(cut + 1)];
    }
    o += lines.length === 1
      ? `<text x="${L - 12}" y="${y + H / 2 + 4}" font-size="14" text-anchor="end" fill="#333333">${esc(lines[0])}</text>`
      : `<text font-size="13" text-anchor="end" fill="#333333"><tspan x="${L - 12}" y="${y + H / 2 - 3}">${esc(lines[0])}</tspan><tspan x="${L - 12}" y="${y + H / 2 + 11}">${esc(lines[1])}</tspan></text>`;
    if (w > 0.5) {
      o += `<rect x="${l}" y="${y}" width="${w}" height="${H}" rx="4" fill="${col}"/>`;
    } else {
      o += `<line x1="${l}" y1="${y + 3}" x2="${l}" y2="${y + H - 3}" stroke="#B8C2BB"/>`;
    }
    // Тонкая связка к началу следующей полосы
    if (k < n - 1) o += `<line x1="${x(ends[k + 1][1])}" y1="${y + H}" x2="${x(ends[k + 1][1])}" y2="${y + G}" stroke="#B8C2BB" stroke-dasharray="2 2"/>`;
    const sign = it.pp > 0 ? "+" : it.pp < 0 ? "−" : "";
    const lab = `${sign}${Math.abs(it.pp).toFixed(1).replace(".", ",")} п.п.`;
    // Подпись снаружи полосы: у отрицательной слева, но если слева не хватает места до названий признаков, то справа
    const right = it.pp >= 0 || l - 6 - lab.length * 7 < L + 4;
    o += w > 70
      ? `<text x="${(l + r) / 2}" y="${y + H / 2 + 4}" font-size="12" font-weight="600" text-anchor="middle" fill="#fff">${lab}</text>`
      : `<text x="${right ? r + 6 : l - 6}" y="${y + H / 2 + 4}" font-size="12" font-weight="600" text-anchor="${right ? "start" : "end"}" fill="${it.pp === 0 ? "#7C847F" : it.pp > 0 ? "#B50F3D" : "#2A7FCC"}">${lab}</text>`;
  });
  return `<svg class="wf" viewBox="0 0 ${W} ${bottom + 46}" role="img" aria-label="Каскад вкладов признаков от ${Math.round(base * 100)} % до ${fmtProb(prob)}">${o}</svg>`;
}

// Отток по месяцам: светло-зелёные столбики это факт, красный столбик это прогноз
function forecastChart(history, forecast) {
  const rows = history.map((h) => ({ label: h.label, v: h.share * 100, fc: false }));
  rows.push({ label: forecast.label, v: forecast.share * 100, fc: true });
  const W = 680, H = 215, L = 34, B = 40, T = 22, R = 8;
  const max = Math.max(...rows.map((r) => r.v)) * 1.18 || 1;
  const bw = (W - L - R) / rows.length;
  const y = (v) => T + (H - T - B) * (1 - v / max);
  const grid = [0, 0.25, 0.5, 0.75, 1].map((t) => t * max).map((t) => `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}" stroke="#EEF2EF"/><text x="${L - 6}" y="${y(t) + 4}" font-size="11" fill="#7C847F" text-anchor="end">${t.toFixed(0)}</text>`).join("");
  const bars = rows.map((r, i) => {
    const w = Math.min(30, bw * 0.64), x = L + i * bw + (bw - w) / 2;
    // Подпись прогноза («декабрь 2026») приводим к виду остальных месяцев («дек 26»)
    const lab = r.label.replace(/^(\S{3})\S* \d\d(\d\d)$/, "$1 $2");
    return `<rect x="${x}" y="${y(r.v)}" width="${w}" height="${H - B - y(r.v)}" rx="7" fill="${r.fc ? COLORS.высокий : "#CDEBD6"}"><title>${esc(r.label)}: ${fmt1(r.v)} %</title></rect>
      <text x="${x + w / 2}" y="${y(r.v) - 6}" font-size="12" font-weight="600" fill="#333333" text-anchor="middle">${fmt1(r.v)}</text>
      <text x="${x + w / 2}" y="${H - B + 18}" font-size="11" fill="#7C847F" text-anchor="middle">${esc(lab)}</text>`;
  }).join("");
  return `<svg class="chart-wide" viewBox="0 0 ${W} ${H}" role="img" aria-label="Отток по месяцам и прогноз">${grid}${bars}
    <text x="${L}" y="12" font-size="11" fill="#7C847F">Ушло клиентов за месяц, % от активных</text></svg>
    <div class="legend"><span><span class="dot" style="background:#CDEBD6"></span>факт</span><span><span class="dot" style="background:${COLORS.высокий}"></span>прогноз</span></div>`;
}


// Группы риска одной полосой: число клиентов сверху, под полосой три колонки
function riskStack(groups, total) {
  const order = ["высокий", "средний", "низкий"], range = { высокий: "от 50 %", средний: "20–50 %", низкий: "до 20 %" };
  const label = order.map((g) => `${g} ${fmtPct(groups[g].share)}`).join(", ");
  return `<div class="risk-top"><b class="num">${fmtInt(total)}</b><span class="sub">клиентов</span></div>
    <div class="stackbar" role="img" aria-label="Группы риска: ${label}">${order.map((g) => `<span style="flex:${Math.max(groups[g].share, 0.004)};background:${COLORS[g]}"></span>`).join("")}</div>
    <div class="risk-cols">${order.map((g) => `<div><span class="name"><span class="dot" style="background:${COLORS[g]}"></span>${cap1(g)}</span>
      <span class="count num">${fmtInt(groups[g].count)}</span><span class="sub num">${fmtPct(groups[g].share)} · ${range[g]}</span></div>`).join("")}</div>`;
}

// Список признаков: название и доля в строке, под ней тонкая полоса с градиентом
function impList(imp) {
  const max = imp[0].share || 1;
  return `<div class="imp">${imp.map((i) => `<div class="imp-row"><div class="imp-top"><span>${esc(i.name)}</span><b class="num">${fmtPct(i.share)}</b></div>
    <div class="imp-track"><div class="imp-fill" style="width:${Math.max(2, (i.share / max) * 100)}%"></div></div></div>`).join("")}</div>`;
}
