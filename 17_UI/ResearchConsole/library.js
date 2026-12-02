/* Document Library: lists /api/library and sends the user's changes. Server text always
   goes in through textContent (folder names and paths are user text). */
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
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

let polling = null;

async function call(method, url, body) {
  const response = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((item) => item.msg).join("; ") : data.detail;
    throw new Error(detail || `The server answered ${response.status}.`);
  }
  return data;
}

async function load() {
  try {
    const data = await call("GET", "/api/library");
    $("#offline").hidden = true;
    draw(data);
    clearTimeout(polling);
    if (data.indexing) polling = setTimeout(load, 1500);
  } catch (error) {
    $("#offline").hidden = false;
    $("#lib-state").textContent = "Not connected.";
  }
}

function draw(data) {
  const state = $("#lib-state");
  if (data.indexing) {
    state.replaceChildren(el("span", { class: "spin", "aria-hidden": "true" }), "Reading the folders… new files are being read and indexed.");
  } else if (data.error) {
    state.replaceChildren(el("span", { class: "danger", text: `Could not read the folders: ${data.error}` }));
  } else {
    const on = data.folders.filter((folder) => folder.enabled);
    const files = on.reduce((sum, folder) => sum + folder.read_count, 0);
    const when = data.built_at ? ` · read ${new Date(data.built_at).toLocaleString()}` : "";
    state.textContent = `${on.length} folder${on.length === 1 ? "" : "s"} searched · ${files} file${files === 1 ? "" : "s"} readable${when}`;
  }
  $("#refresh").disabled = Boolean(data.indexing);

  const list = $("#folders");
  if (!data.folders.length) {
    list.replaceChildren(el("div", { class: "card empty", text: "No folders yet. Add one above." }));
    return;
  }
  list.replaceChildren(...data.folders.map((folder) => card(folder, data.indexing)));
}

function card(folder, indexing) {
  const library = folder.origin === "library";
  const chips = [
    el("span", { class: `chip ${library ? "" : "config"}`, text: library ? folder.label : "from config" }),
  ];
  if (!folder.available) chips.push(el("span", { class: "chip warn", text: "folder missing" }));
  else if (!folder.enabled) chips.push(el("span", { class: "chip", text: "off" }));

  const counts = folder.enabled && folder.indexed
    ? [
      el("span", {}, el("strong", { text: String(folder.read_count) }), ` file${folder.read_count === 1 ? "" : "s"} read`),
      folder.skipped.length
        ? el("span", { class: "count-skip" }, el("strong", { text: String(folder.skipped.length) }), " skipped")
        : el("span", { text: "nothing skipped" }),
    ]
    : [el("span", { text: folder.enabled ? (indexing ? "Reading…" : "Not read yet") : "Not searched while off" })];

  const actions = [];
  if (library) {
    const toggle = el("input", {
      type: "checkbox",
      role: "switch",
      "aria-label": `Search ${folder.name}`,
      onchange: async (event) => {
        event.target.disabled = true;
        try {
          await call("PATCH", `/api/library/${encodeURIComponent(folder.label)}`, { enabled: event.target.checked });
        } catch (error) {
          alert(error.message);
        }
        load();
      },
    });
    toggle.checked = folder.enabled;
    toggle.disabled = indexing;
    actions.push(el("label", { class: "switch" }, toggle, folder.enabled ? "On" : "Off"));
    actions.push(el("button", {
      type: "button",
      class: "text-button danger",
      text: "Remove",
      disabled: indexing,
      onclick: async () => {
        if (!confirm(`Remove “${folder.name}” from the library?\n\nThe files themselves are not touched.`)) return;
        try {
          await call("DELETE", `/api/library/${encodeURIComponent(folder.label)}`);
        } catch (error) {
          alert(error.message);
        }
        load();
      },
    }));
  }

  const details = [];
  if (folder.enabled && folder.indexed && (folder.read.length || folder.skipped.length)) {
    details.push(el("details", {},
      el("summary", { text: "Show files" }),
      el("ul", { class: "file-list" },
        ...folder.skipped.map((file) => el("li", {},
          el("span", { class: "file", text: file.name }),
          el("span", { class: "why", text: file.reason }))),
        ...folder.read.map((file) => el("li", {}, el("span", { class: "file", text: file }))),
      ),
    ));
  }

  return el("article", { class: `card folder ${folder.enabled ? "" : "off"}` },
    el("h2", { class: "folder-title" }, el("span", { text: folder.name }), ...chips),
    el("div", { class: "folder-actions" }, ...actions),
    el("p", { class: "folder-path", text: folder.path }),
    el("p", { class: "folder-counts" }, ...counts),
    ...details,
  );
}

$("#add-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const note = $("#add-note");
  const button = $("#add-button");
  const path = $("#add-path").value.trim();
  if (!path) return;
  button.disabled = true;
  note.className = "form-note small";
  note.textContent = "Checking the folder…";
  try {
    await call("POST", "/api/library", { name: $("#add-name").value.trim(), path });
    note.className = "form-note small good";
    note.textContent = "Added. Its files are being read now; questions can use it once that finishes.";
    $("#add-name").value = "";
    $("#add-path").value = "";
  } catch (error) {
    note.className = "form-note small bad";
    note.textContent = error.message;
  } finally {
    button.disabled = false;
    load();
  }
});

$("#refresh").addEventListener("click", async () => {
  try {
    await call("POST", "/api/library/refresh");
  } catch (error) {
    alert(error.message);
  }
  load();
});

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
