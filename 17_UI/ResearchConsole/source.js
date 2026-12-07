/* Cited source: the text the search read from one document, scrolled to the cited lines.
   Document text always goes in through textContent; it is data, never markup. */
"use strict";

const $ = (selector) => document.querySelector(selector);
const store = {
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* private window */ } },
};

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const PAGE_MARKER = /^\[Page (\d+)\]$/;

function fail(message) {
  const box = $("#src-error");
  box.textContent = message;
  box.hidden = false;
}

async function load() {
  const params = new URLSearchParams(location.search);
  const id = params.get("id");
  if (!id) return fail("No source was named. Open a source from an answer's evidence.");
  const start = Math.max(1, parseInt(params.get("start") || "1", 10) || 1);
  const end = Math.max(start, parseInt(params.get("end") || String(start), 10) || start);
  const page = parseInt(params.get("page") || "", 10) || null;
  const query = new URLSearchParams({ id, start: String(start), end: String(end) });
  let data;
  try {
    const response = await fetch(`/api/source/text?${query}`);
    if (!response.ok) {
      return fail(response.status === 404
        ? "This file is no longer available: it was moved, removed, or its folder was taken out of the library."
        : `The console could not read this file (${response.status}).`);
    }
    data = await response.json();
  } catch {
    return fail("The console server isn't answering. Start it from 11_Projects/OperatorResearchEngine and reload.");
  }

  document.title = `${data.name} · Cited Source`;
  $("#src-name").textContent = data.name;
  const where = page ? `page ${page} · ` : "";
  $("#src-where").textContent = `${data.path} · ${where}lines ${data.start}–${data.end} of ${data.total_lines}`;
  const original = $("#src-original");
  original.href = `/api/source/file?id=${encodeURIComponent(id)}${data.pdf && page ? `#page=${page}` : ""}`;
  original.textContent = data.pdf ? (page ? `Open PDF at page ${page}` : "Open PDF") : "Download original";
  if (!data.pdf) original.removeAttribute("target");
  original.hidden = false;

  const last = data.first_line + data.lines.length - 1;
  if (data.first_line > 1 || last < data.total_lines) {
    const note = $("#src-note");
    note.textContent = `Showing lines ${data.first_line}–${last} around the cited passage.`;
    note.hidden = false;
  }

  let firstCited = null;
  const items = data.lines.map((text, index) => {
    const number = data.first_line + index;
    const cited = number >= data.start && number <= data.end;
    const marker = PAGE_MARKER.exec(text.trim());
    const item = el("li", { class: `src-line${cited ? " cited" : ""}${marker ? " page-mark" : ""}`, value: String(number) },
      el("span", { class: "src-num", text: String(number), "aria-hidden": "true" }),
      el("span", { class: "src-text", text: marker ? `Page ${marker[1]}` : text || " " }));
    if (cited && !firstCited) firstCited = item;
    return item;
  });
  $("#src-lines").replaceChildren(...items);
  if (firstCited) {
    // Only the text panel scrolls, so the file name and links stay in view.
    const panel = $(".src-card");
    panel.scrollTop = Math.max(0, firstCited.offsetTop - panel.clientHeight / 3);
  }
}

const savedTheme = store.get("console.theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$("#theme-toggle").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  const next = dark ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  store.set("console.theme", next);
});

load();
