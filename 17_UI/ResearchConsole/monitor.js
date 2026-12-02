/* Engine Health: reads /api/monitoring and draws it. Text from the server always goes in
   through textContent (run questions are user text). */
"use strict";

const $ = (selector) => document.querySelector(selector);
const SVG = "http://www.w3.org/2000/svg";
const store = {
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* private window */ } },
};
const query = new URLSearchParams(location.search);
const state = {
  days: Number(query.get("days")) || Number(store.get("monitor.days")) || 30,
  scope: ["mine", "benchmarks", "all"].includes(query.get("scope")) ? query.get("scope") : store.get("monitor.scope") || "mine",
  data: null,
};

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "style") node.setAttribute("style", value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

const fmt = (n) => (n == null ? "—" : n >= 10000 ? `${(n / 1000).toFixed(n >= 100000 ? 0 : 1)}K` : n.toLocaleString());
const pct = (part, whole) => (whole ? Math.round((part / whole) * 100) : 0);
const dayLabel = (iso) => new Date(`${iso}T00:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric" });

const STATUS = [
  { key: "passed", label: "Passed", color: "var(--status-good)", icon: "✓", cls: "good" },
  { key: "partial", label: "Partial", color: "var(--status-warning)", icon: "~", cls: "warning" },
  { key: "failed", label: "Failed", color: "var(--status-critical)", icon: "✕", cls: "critical" },
];
const LEVELS = [
  { key: "high", label: "High", color: "var(--conf-high)" },
  { key: "medium", label: "Medium", color: "var(--conf-medium)" },
  { key: "low", label: "Low", color: "var(--conf-low)" },
];

/* ---------------------------------------------------------------- tooltip */

const tooltip = $("#tooltip");
function showTip(event, title, rows) {
  tooltip.replaceChildren(
    el("div", { class: "tt-title", text: title }),
    ...rows.map((row) => el("div", { class: "tt-row" },
      el("span", { class: "key", style: `background:${row.color}` }),
      el("b", { text: row.value }),
      el("span", { class: "tt-name", text: row.name }))),
  );
  tooltip.hidden = false;
  const box = event.currentTarget?.getBoundingClientRect?.();
  const x = event.clientX ?? (box ? box.left + box.width / 2 : 0);
  const y = event.clientY ?? (box ? box.top : 0);
  const width = tooltip.offsetWidth;
  tooltip.style.left = `${Math.min(window.innerWidth - width - 8, Math.max(8, x + 14))}px`;
  tooltip.style.top = `${Math.max(8, y - tooltip.offsetHeight - 10)}px`;
}
const hideTip = () => { tooltip.hidden = true; };

/* ---------------------------------------------------------------- figures */

function drawKpis(data) {
  const graded = data.graded || 0;
  const passed = data.verdicts.passed || 0;
  const conf = data.confidence;
  const rated = conf.high + conf.medium + conf.low;
  const tile = (label, value, note) => el("div", { class: "tile" },
    el("div", { class: "tile-label", text: label }),
    el("div", { class: "tile-value", text: value }),
    el("div", { class: "tile-note", text: note }));
  $("#kpis").replaceChildren(
    tile("Questions", fmt(data.questions), `${fmt(graded)} graded`),
    tile("Passed", graded ? `${pct(passed, graded)}%` : "—", `${fmt(passed)} of ${fmt(graded)} graded`),
    tile("High confidence", rated ? `${pct(conf.high, rated)}%` : "—",
      rated ? `${fmt(conf.high)} of ${fmt(rated)} rated` : "rated since Dec 2, 2026"),
    tile("Typical time", data.seconds.median != null ? `${data.seconds.median} s` : "—",
      data.seconds.p90 != null ? `9 in 10 under ${data.seconds.p90} s` : ""),
  );
}

/* Outcomes per day: stacked columns, status colors with icon + label legend. */
function drawOutcomes(days) {
  $("#outcomes-legend").replaceChildren(...STATUS.map((s) => el("span", {},
    el("span", { class: `status-icon ${s.cls}`, style: `background:${s.color}`, text: s.icon }), s.label)));
  const box = $("#outcomes");
  const total = days.reduce((sum, d) => sum + d.passed + d.partial + d.failed, 0);
  if (!total) { box.replaceChildren(el("p", { class: "empty", text: "No graded runs in this range." })); drawOutcomeTable(days); return; }
  const W = Math.max(320, box.clientWidth || 720), H = 220, left = 36, right = 8, top = 8, bottom = 26;
  const max = Math.max(1, ...days.map((d) => d.passed + d.partial + d.failed));
  const step = niceStep(max);
  const yMax = Math.ceil(max / step) * step;
  const plotW = W - left - right, plotH = H - top - bottom;
  const slot = plotW / days.length;
  const barW = Math.max(2, Math.min(24, slot * 0.62));
  const y = (v) => top + plotH - (v / yMax) * plotH;
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Graded runs per day, ${total} in total` });
  for (let v = 0; v <= yMax; v += step) {
    root.append(svg("line", { class: v ? "gridline" : "baseline", x1: left, x2: W - right, y1: y(v), y2: y(v) }));
    const t = svg("text", { class: "tick", x: left - 6, y: y(v) + 4, "text-anchor": "end" }); t.textContent = fmt(v); root.append(t);
  }
  const labelEvery = Math.ceil(days.length / Math.max(2, Math.floor(plotW / 64)));
  days.forEach((d, i) => {
    const x = left + i * slot + (slot - barW) / 2;
    const group = svg("g", { class: "col-group" });
    let base = 0;
    const parts = STATUS.map((s) => ({ ...s, value: d[s.key] })).filter((p) => p.value > 0);
    parts.forEach((p, index) => {
      const y0 = y(base), y1 = y(base + p.value);
      const isTop = index === parts.length - 1;
      const h = Math.max(1, y0 - y1 - (index > 0 ? 2 : 0));
      const yTop = y1;
      group.append(svg("path", { class: "seg-mark", fill: p.color, d: columnPath(x, yTop, barW, h, isTop ? 4 : 0) }));
      base += p.value;
    });
    const hit = svg("rect", { class: "hit", x: left + i * slot, y: top, width: slot, height: plotH, tabindex: "0",
      "aria-label": `${dayLabel(d.day)}: ${d.passed} passed, ${d.partial} partial, ${d.failed} failed` });
    const tip = (event) => showTip(event, dayLabel(d.day), STATUS.map((s) => ({ color: s.color, value: fmt(d[s.key]), name: s.label })));
    hit.addEventListener("pointermove", tip); hit.addEventListener("focus", tip);
    hit.addEventListener("pointerleave", hideTip); hit.addEventListener("blur", hideTip);
    group.append(hit);
    root.append(group);
    if (i % labelEvery === 0) {
      const t = svg("text", { class: "tick", x: left + i * slot + slot / 2, y: H - 8, "text-anchor": "middle" });
      t.textContent = dayLabel(d.day); root.append(t);
    }
  });
  box.replaceChildren(root);
  drawOutcomeTable(days);
}

/* A column with rounded top corners only (square at the baseline). */
function columnPath(x, y, w, h, r) {
  r = Math.min(r, w / 2, h);
  return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
}

function niceStep(max) {
  const raw = max / 4;
  const power = 10 ** Math.floor(Math.log10(Math.max(raw, 1)));
  return [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw) || power * 10;
}

function drawOutcomeTable(days) {
  const rows = days.filter((d) => d.passed + d.partial + d.failed);
  $("#outcomes-table").replaceChildren(rows.length ? el("div", { class: "table-scroll" }, el("table", { class: "mon-table" },
    el("thead", {}, el("tr", {}, el("th", { text: "Day" }), ...STATUS.map((s) => el("th", { class: "num", text: s.label })))),
    el("tbody", {}, ...rows.map((d) => el("tr", {}, el("td", { text: dayLabel(d.day) }),
      ...STATUS.map((s) => el("td", { class: "num", text: fmt(d[s.key]) }))))))) : el("p", { class: "empty", text: "No graded runs." }));
}

/* Typical time: one series, a line with end-dots, crosshair tooltip. */
function drawSpeed(days) {
  const box = $("#speed");
  const points = days.map((d, i) => ({ ...d, i })).filter((d) => d.median_seconds != null);
  if (!points.length) { box.replaceChildren(el("p", { class: "empty", text: "No timed runs in this range." })); drawSpeedTable(points); return; }
  const W = Math.max(320, box.clientWidth || 720), H = 180, left = 36, right = 12, top = 10, bottom = 26;
  const max = Math.max(1, ...points.map((p) => p.median_seconds));
  const step = niceStep(max), yMax = Math.ceil(max / step) * step;
  const plotW = W - left - right, plotH = H - top - bottom;
  const x = (i) => left + (days.length === 1 ? plotW / 2 : (i / (days.length - 1)) * plotW);
  const y = (v) => top + plotH - (v / yMax) * plotH;
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Median seconds per question, per day" });
  for (let v = 0; v <= yMax; v += step) {
    root.append(svg("line", { class: v ? "gridline" : "baseline", x1: left, x2: W - right, y1: y(v), y2: y(v) }));
    const t = svg("text", { class: "tick", x: left - 6, y: y(v) + 4, "text-anchor": "end" }); t.textContent = `${fmt(v)}s`; root.append(t);
  }
  const labelEvery = Math.ceil(days.length / Math.max(2, Math.floor(plotW / 64)));
  days.forEach((d, i) => {
    if (i % labelEvery) return;
    const t = svg("text", { class: "tick", x: x(i), y: H - 8, "text-anchor": "middle" }); t.textContent = dayLabel(d.day); root.append(t);
  });
  root.append(svg("path", { class: "line", d: points.map((p, k) => `${k ? "L" : "M"}${x(p.i)},${y(p.median_seconds)}`).join(" ") }));
  const last = points[points.length - 1];
  for (const p of points.length <= 40 ? points : [last]) root.append(svg("circle", { class: "dot", cx: x(p.i), cy: y(p.median_seconds), r: 4 }));
  const endLabel = svg("text", { class: "tick", x: Math.min(W - right, x(last.i)), y: y(last.median_seconds) - 10, "text-anchor": "end" });
  endLabel.textContent = `${last.median_seconds}s`; root.append(endLabel);
  const cross = svg("line", { class: "crosshair", y1: top, y2: top + plotH, visibility: "hidden" });
  root.append(cross);
  const hit = svg("rect", { class: "hit", x: left, y: top, width: plotW, height: plotH, tabindex: "0", "aria-label": "Move along the chart for each day's value" });
  const nearest = (clientX) => {
    const rect = root.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    return points.reduce((best, p) => (Math.abs(x(p.i) - px) < Math.abs(x(best.i) - px) ? p : best), points[0]);
  };
  const move = (event, p) => {
    cross.setAttribute("x1", x(p.i)); cross.setAttribute("x2", x(p.i)); cross.setAttribute("visibility", "visible");
    showTip(event, dayLabel(p.day), [{ color: "var(--series-1)", value: `${p.median_seconds} s`, name: "median per question" }]);
  };
  hit.addEventListener("pointermove", (event) => move(event, nearest(event.clientX)));
  hit.addEventListener("focus", (event) => move(event, last));
  const leave = () => { cross.setAttribute("visibility", "hidden"); hideTip(); };
  hit.addEventListener("pointerleave", leave); hit.addEventListener("blur", leave);
  root.append(hit);
  box.replaceChildren(root);
  drawSpeedTable(points);
}

function drawSpeedTable(points) {
  $("#speed-table").replaceChildren(points.length ? el("div", { class: "table-scroll" }, el("table", { class: "mon-table" },
    el("thead", {}, el("tr", {}, el("th", { text: "Day" }), el("th", { class: "num", text: "Median seconds" }))),
    el("tbody", {}, ...points.map((p) => el("tr", {}, el("td", { text: dayLabel(p.day) }), el("td", { class: "num", text: `${p.median_seconds}` })))))) : el("p", { class: "empty", text: "No timed runs." }));
}

/* Confidence mix: one tall segmented bar with its legend. */
function drawConfidence(conf) {
  const total = conf.high + conf.medium + conf.low;
  if (!total) {
    $("#confidence").replaceChildren(el("p", { class: "empty", text: "No rated answers in this range (confidence is recorded since Dec 2, 2026)." }));
    return;
  }
  const parts = LEVELS.filter((l) => conf[l.key] > 0);
  const bar = el("div", { class: "segbar", role: "img", "aria-label": LEVELS.map((l) => `${l.label} ${conf[l.key]}`).join(", ") },
    ...parts.map((l) => {
      const share = pct(conf[l.key], total);
      const part = el("div", { class: `part ${l.key}`, style: `flex:${conf[l.key]} 1 0;background:${l.color}`, tabindex: "0",
        "aria-label": `${l.label} confidence: ${conf[l.key]} (${share}%)` });
      if (conf[l.key] / total >= 0.12) part.textContent = `${share}%`;
      const tip = (event) => showTip(event, `${l.label} confidence`, [{ color: l.color, value: `${fmt(conf[l.key])} (${share}%)`, name: "answers" }]);
      part.addEventListener("pointermove", tip); part.addEventListener("focus", tip);
      part.addEventListener("pointerleave", hideTip); part.addEventListener("blur", hideTip);
      return part;
    }));
  const legend = el("div", { class: "legend" }, ...LEVELS.map((l) => el("span", {},
    el("span", { class: "swatch", style: `background:${l.color}` }), `${l.label} · ${fmt(conf[l.key])}`)));
  $("#confidence").replaceChildren(bar, legend);
}

/* Calibration: a meter per level, right / total. */
function drawCalibration(calibration) {
  const levels = LEVELS.filter((l) => calibration[l.key]);
  if (!levels.length) {
    $("#calibration").replaceChildren(el("p", { class: "empty", text: "No benchmark run with confidence yet. Run an answer key to measure it." }));
    return;
  }
  $("#calibration").replaceChildren(...levels.map((l) => {
    const entry = calibration[l.key];
    const share = pct(entry.right, entry.total);
    return el("div", { class: "meter-row" },
      el("span", { class: "meter-name", text: l.label }),
      el("span", { class: "meter", role: "img", "aria-label": `${l.label}: ${entry.right} of ${entry.total} right` },
        el("span", { style: `width:${share}%` })),
      el("span", { class: "meter-figure", text: `${entry.right}/${entry.total} right · ${share}%` }));
  }), el("p", { class: "small muted", text: "If “high” stays near 100%, high-confidence answers can be relied on." }));
}

/* Tools used: ranked bars, one hue, value at the tip. */
function drawTools(tools) {
  if (!tools.length) { $("#tools").replaceChildren(el("p", { class: "empty", text: "No tool calls in this range." })); return; }
  const max = tools[0].count;
  const names = { read_only_file_search: "Document search", read_only_file_reader: "File reader", table_calculate: "Table maths",
    calculator: "Calculator", web_search: "Web search", memory_recall: "Memory recall" };
  $("#tools").replaceChildren(el("div", { class: "bars" }, ...tools.slice(0, 8).map((t) => el("div", { class: "bar-row" },
    el("span", { class: "bar-name", text: names[t.tool] || t.tool, title: t.tool }),
    // Bars share one scale: the largest spans 85% of the track, leaving room for its value.
    el("span", { class: "bar-track" },
      el("span", { class: "bar", style: `width:max(2px, ${(t.count / max) * 85}%)`, "aria-hidden": "true" }),
      el("span", { class: "bar-value", text: fmt(t.count) }))))));
}

function drawBenchmarks(benchmarks) {
  if (!benchmarks.datasets.length) { $("#benchmarks").replaceChildren(el("p", { class: "empty", text: "No benchmark runs yet." })); return; }
  $("#benchmarks").replaceChildren(el("div", { class: "table-scroll" }, el("table", { class: "mon-table" },
    el("thead", {}, el("tr", {}, el("th", { text: "Test set" }), el("th", { class: "num", text: "Latest" }),
      el("th", { class: "num", text: "Agrees" }), el("th", { class: "num", text: "False passes" }), el("th", { text: "Earlier runs" }))),
    el("tbody", {}, ...benchmarks.datasets.map((d) => {
      const [latest, ...earlier] = d.runs;
      return el("tr", {},
        el("td", { text: d.dataset.replace(/_v\d+$/, "") }),
        el("td", { class: "num", text: `${latest.right}/${latest.total}` }),
        el("td", { class: "num", text: `${latest.agreement}/${latest.total}` }),
        el("td", { class: "num", text: String(latest.false_passes) }),
        el("td", { class: "small muted", text: earlier.map((r) => `${r.right}/${r.total}`).join(" · ") || "—" }));
    })))));
}

function drawAttention(rows) {
  if (!rows.length) { $("#attention").replaceChildren(el("p", { class: "empty", text: "Nothing failed or low-confidence in this range." })); return; }
  const status = Object.fromEntries(STATUS.map((s) => [s.key, s]));
  $("#attention").replaceChildren(el("div", { class: "table-scroll" }, el("table", { class: "mon-table" },
    el("thead", {}, el("tr", {}, el("th", { text: "When" }), el("th", { text: "Question" }), el("th", { text: "Grade" }),
      el("th", { text: "Confidence" }), el("th", { text: "Why" }))),
    el("tbody", {}, ...rows.map((r) => {
      const s = status[r.verdict];
      return el("tr", {},
        el("td", { class: "small muted", text: new Date(r.started_at).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) }),
        el("td", {}, el("a", { href: `index.html#run=${encodeURIComponent(r.run_id)}`, text: r.goal || "(no question)" })),
        el("td", {}, s ? el("span", { class: "pill" }, el("span", { class: `status-icon ${s.cls}`, style: `background:${s.color}`, text: s.icon }), s.label) : r.verdict),
        el("td", { text: r.confidence || "—" }),
        el("td", { class: "small muted", text: r.reason || "" }));
    })))));
}

/* ---------------------------------------------------------------- loading */

async function load() {
  $("#frame").classList.add("loading");
  try {
    const params = new URLSearchParams({ days: state.days, scope: state.scope });
    const response = await fetch(`/api/monitoring?${params}`);
    if (!response.ok) throw new Error(String(response.status));
    state.data = await response.json();
    $("#offline").hidden = true;
    render();
    $("#loaded").textContent = `Updated ${new Date().toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}`;
  } catch {
    $("#offline").hidden = false;
  } finally {
    $("#frame").classList.remove("loading");
  }
}

function render() {
  const data = state.data;
  if (!data) return;
  drawKpis(data);
  drawOutcomes(data.per_day);
  drawSpeed(data.per_day);
  drawConfidence(data.confidence);
  drawCalibration(data.benchmarks.calibration);
  drawTools(data.tools);
  drawBenchmarks(data.benchmarks);
  drawAttention(data.attention);
}

function bindSeg(id, key, parse) {
  for (const button of document.querySelectorAll(`#${id} button`)) {
    const value = parse(button.dataset[key]);
    button.classList.toggle("on", value === state[key]);
    button.setAttribute("aria-checked", String(value === state[key]));
    button.setAttribute("role", "radio");
    button.addEventListener("click", () => {
      state[key] = value;
      store.set(`monitor.${key}`, String(value));
      for (const other of document.querySelectorAll(`#${id} button`)) {
        const on = other === button;
        other.classList.toggle("on", on);
        other.setAttribute("aria-checked", String(on));
      }
      load();
    });
  }
}

bindSeg("range", "days", Number);
bindSeg("scope", "scope", String);
for (const toggle of document.querySelectorAll(".table-toggle")) {
  toggle.addEventListener("click", () => {
    const table = $(`#${toggle.dataset.for}-table`);
    table.hidden = !table.hidden;
    toggle.textContent = table.hidden ? "Table" : "Chart only";
  });
}
const savedTheme = store.get("console.theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$("#theme-toggle").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : window.matchMedia("(prefers-color-scheme: dark)").matches;
  const next = dark ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  store.set("console.theme", next);
});
let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(render, 150); });
load();
