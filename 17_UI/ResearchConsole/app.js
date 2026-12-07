"use strict";
/* Research Console: streams one run at a time and draws it on a living map of the agent. */

const $ = (selector, root = document) => root.querySelector(selector);
const SVG = "http://www.w3.org/2000/svg";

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

function svg(tag, attributes = {}) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}

/* ---------------------------------------------------------------- the body map */

const GLYPHS = {
  brain: "M9 5.5a3.5 3.5 0 0 1 6 0 3.5 3.5 0 0 1 3.5 5 3.5 3.5 0 0 1-1.5 6.2A3.5 3.5 0 0 1 12 19a3.5 3.5 0 0 1-5-2.3A3.5 3.5 0 0 1 5.5 10.5 3.5 3.5 0 0 1 9 5.5Z M12 5v14 M9 10h-1.5 M15 13h1.5",
  search: "M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 1 0 0-13Z M15.5 15.5 20 20",
  reader: "M7 3h7l4 4v14H7Z M14 3v4h4 M9.5 12h6 M9.5 16h6",
  table: "M4 5h16v14H4Z M4 10h16 M4 15h16 M10 5v14",
  calc: "M6 3h12v18H6Z M9 7h6 M9 12h.01 M12 12h.01 M15 12h.01 M9 16h.01 M12 16h.01 M15 16h.01",
  grader: "M12 3l7 3v6c0 4-3 7.5-7 9-4-1.5-7-5-7-9V6Z M9 12l2 2 4-4",
  memory: "M5 7c0-2.5 14-2.5 14 0v10c0 2.5-14 2.5-14 0Z M5 7c0 2.5 14 2.5 14 0 M5 12c0 2.5 14 2.5 14 0",
  web: "M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18Z M3 12h18 M12 3c3 3 3 15 0 18 M12 3c-3 3-3 15 0 18",
};

const NODES = {
  brain: { x: 320, y: 78, r: 31, label: "Brain", sub: "model" },
  grader: { x: 545, y: 78, r: 25, label: "Grader", sub: "checks facts" },
  memory: { x: 95, y: 78, r: 23, label: "Memory", sub: "verified findings" },
  search: { x: 150, y: 178, r: 25, label: "Senses", sub: "search" },
  reader: { x: 270, y: 196, r: 25, label: "Reader", sub: "reads files" },
  table: { x: 390, y: 196, r: 25, label: "Table maths", sub: "sums rows" },
  calc: { x: 510, y: 178, r: 25, label: "Calculator", sub: "arithmetic" },
  web: { x: 45, y: 196, r: 21, label: "Web", sub: "searches online" },
};
const LINKS = [
  ["brain", "grader"], ["brain", "memory"], ["brain", "search"], ["brain", "reader"],
  ["brain", "table"], ["brain", "calc"], ["search", "web"],
];
const TOOL_NODE = {
  read_only_file_search: "search",
  read_only_file_reader: "reader",
  table_calculate: "table",
  calculator: "calc",
  web_search: "web",
  memory_recall: "memory",
};
const TOOL_LABEL = {
  read_only_file_search: "Searched the documents",
  read_only_file_reader: "Read a file",
  table_calculate: "Calculated over table rows",
  calculator: "Calculated",
  web_search: "Searched the web",
  memory_recall: "Recalled verified findings",
};
const PHASE_LABEL = {
  plan: "Planning the research",
  plan_correction: "Fixing its plan",
  observe: "Deciding whether it needs more evidence",
  answer: "Writing the answer",
  answer_correction: "Correcting the answer",
  answer_followup: "Answering after a follow-up search",
  answer_bridge: "Answering across documents",
  answer_web: "Answering from web results",
  resolve: "Working out what the follow-up refers to",
  tool_argument_repair: "Fixing a tool request",
  critique: "Reviewing its own answer",
};
const CHECK_LABEL = {
  task_completion: "Produced an answer",
  factual_grounding: "Cites evidence from this run",
  plan_adherence: "Finished its plan",
  tool_correctness: "Used tools correctly",
  unsupported_claims: "No unsupported claims",
  output_usefulness: "Direct, with uncertainty stated",
  citation_integrity: "Every citation resolves",
  permission_before_execution: "Permission before every tool call",
  calculator_evidence_consistency: "Calculations match the tool",
  document_evidence_support: "Every number and name is in the sources",
  absence_verified: "A source confirms what is missing",
};
const VERDICT_NOTE = {
  passed: "Every fact it states was found in the text it cites.",
  partial: "Answered, but at least one check could not confirm it.",
  failed: "The grader could not confirm this answer. Treat it with caution.",
};

const map = { nodes: {}, links: {} };

function linkPath(a, b) {
  const midY = (a.y + b.y) / 2;
  if (Math.abs(a.y - b.y) < 4) return `M${a.x} ${a.y} L${b.x} ${b.y}`;
  return `M${a.x} ${a.y} C${a.x} ${midY} ${b.x} ${midY} ${b.x} ${b.y}`;
}

function drawMap() {
  const links = $("#links");
  const nodes = $("#nodes");
  for (const [from, to, dormant] of LINKS) {
    const path = svg("path", { d: linkPath(NODES[from], NODES[to]), class: `link${dormant ? " dormant" : ""}` });
    links.append(path);
    map.links[`${from}-${to}`] = path;
  }
  for (const [key, spec] of Object.entries(NODES)) {
    const group = svg("g", {
      class: `node ${key}${spec.dormant ? " dormant" : ""}`,
      transform: `translate(${spec.x} ${spec.y})`,
      tabindex: "0",
    });
    group.append(svg("circle", { class: "halo", r: spec.r + 12 }));
    group.append(svg("circle", { class: "core", r: spec.r }));
    const scale = (spec.r * 1.05) / 24;
    group.append(svg("path", { class: "glyph", d: GLYPHS[key], transform: `scale(${scale}) translate(-12 -12)` }));
    const label = svg("text", { class: "label", y: spec.r + 17 });
    label.textContent = spec.label;
    const sub = svg("text", { class: "sub", y: spec.r + 30 });
    sub.textContent = spec.sub;
    group.append(label, sub);
    const badge = svg("g", { class: "uses-badge", transform: `translate(${spec.r * 0.72} ${-spec.r * 0.72})`, visibility: "hidden" });
    badge.append(svg("circle", { class: "uses-bg", r: 9 }));
    const count = svg("text", { class: "uses", "text-anchor": "middle", "dominant-baseline": "central" });
    badge.append(count);
    group.append(badge);
    nodes.append(group);
    map.nodes[key] = { group, sub, badge, count, uses: 0 };
    attachTip(group, () => (group.classList.contains("dormant")
      ? (key === "web"
        ? "Web: switched off. Turn on web.enabled in the config and add BRAVE_SEARCH_API_KEY to .env."
        : key === "memory"
          ? "Memory: switched off. Turn on memory.enabled in the config."
          : `${spec.label}: part of the planned body, not built yet.`)
      : nodeTip(key)));
  }
}

function setMemory(memory) {
  const node = map.nodes.memory;
  if (!node) return;
  node.group.classList.toggle("dormant", !memory.enabled);
  node.sub.textContent = memory.enabled
    ? `${memory.findings} finding${memory.findings === 1 ? "" : "s"}`
    : "switched off";
  map.links["brain-memory"]?.classList.toggle("dormant", !memory.enabled);
}

function setWeb(on) {
  const node = map.nodes.web;
  if (!node) return;
  node.group.classList.toggle("dormant", !on);
  node.sub.textContent = on ? "searches online" : "switched off";
  map.links["search-web"]?.classList.toggle("dormant", !on);
}

function nodeTip(key) {
  return {
    brain: "The AI model. It plans, chooses tools and writes the answer. Any model can be plugged in here.",
    grader: "Checks every number and name in the answer against the cited text before giving a verdict.",
    search: "Finds passages in your documents, by wording and by meaning.",
    reader: "Reads a stretch of one file, with page and line locations.",
    table: "Computes totals, counts and extremes over spreadsheet rows exactly.",
    calc: "Safe arithmetic, so the model never has to guess a number.",
    memory: "Holds facts you taught it (“remember that …”) and remembers the cited passages of answers that passed grading. A similar question recalls them first, after re-checking that the file is unchanged (web results expire after 30 days).",
    web: "Searches the web (Brave) when your documents don't hold the answer, or when you ask for the web. Web results are checked like documents.",
  }[key];
}

function setNode(key, ...classes) {
  const node = map.nodes[key];
  if (!node) return;
  node.group.classList.remove("active", "ok", "bad");
  for (const name of classes) if (name) node.group.classList.add(name);
}

function bumpUses(key, count) {
  const node = map.nodes[key];
  if (!node) return;
  node.uses = count ?? node.uses + 1;
  node.count.textContent = node.uses;
  node.badge.setAttribute("visibility", node.uses ? "visible" : "hidden");
  node.group.classList.toggle("used", node.uses > 0);
}

function resetMap() {
  for (const key of Object.keys(map.nodes)) {
    setNode(key);
    bumpUses(key, 0);
  }
  for (const path of Object.values(map.links)) path.classList.remove("lit");
  map.nodes.grader.sub.textContent = NODES.grader.sub;
}

function pulse(from, to, kind = "") {
  const forward = map.links[`${from}-${to}`];
  const path = forward || map.links[`${to}-${from}`];
  if (!path || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  path.classList.add("lit");
  const length = path.getTotalLength();
  const dot = svg("circle", { r: 4.5, class: `pulse ${kind}` });
  $("#pulses").append(dot);
  const duration = 650;
  const started = performance.now();
  function frame(now) {
    const t = Math.min(1, (now - started) / duration);
    const eased = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
    const point = path.getPointAtLength((forward ? eased : 1 - eased) * length);
    dot.setAttribute("cx", point.x);
    dot.setAttribute("cy", point.y);
    if (t < 1) requestAnimationFrame(frame);
    else dot.remove();
  }
  requestAnimationFrame(frame);
}

/* ---------------------------------------------------------------- tooltip */

const tooltip = $("#tooltip");
function attachTip(target, text) {
  const show = (event) => {
    const value = typeof text === "function" ? text() : text;
    if (!value) return;
    tooltip.textContent = value;
    tooltip.hidden = false;
    const rect = target.getBoundingClientRect();
    const x = event && event.clientX ? event.clientX : rect.left + rect.width / 2;
    const y = event && event.clientY ? event.clientY : rect.top;
    const width = tooltip.offsetWidth;
    tooltip.style.left = `${Math.max(8, Math.min(window.innerWidth - width - 8, x - width / 2))}px`;
    tooltip.style.top = `${Math.max(8, y - tooltip.offsetHeight - 12)}px`;
  };
  const hide = () => { tooltip.hidden = true; };
  target.addEventListener("mouseenter", show);
  target.addEventListener("mousemove", show);
  target.addEventListener("mouseleave", hide);
  target.addEventListener("focus", show);
  target.addEventListener("blur", hide);
}

/* ---------------------------------------------------------------- status, documents, history */

const state = {
  tier: store.get("console.tier") || null,
  source: null,
  stats: null,
  liveItems: {},
  evidenceFilter: "cited",
  current: null,
  online: false,
};

function setVital(kind, text) {
  $("#pulse-dot").className = `dot ${kind}`;
  $("#vital-state").textContent = text;
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error(`status ${response.status}`);
    const status = await response.json();
    $("#vital-model").textContent = `${status.model} · ${status.provider}`;
    map.nodes.brain.sub.textContent = status.model;
    state.online = true;
    $("#offline").hidden = true;
    $("#ask").disabled = false;
    setVital(status.busy ? "working" : "ready", status.busy ? "Busy" : "Ready");
    drawTiers(status.tiers, status.tier);
    drawFolders(status.folders || []);
    drawDocuments(status.documents, status.unreadable);
    setWeb(Boolean(status.web));
    setMemory(status.memory || { enabled: false, findings: 0 });
    return true;
  } catch (error) {
    state.online = false;
    $("#offline").hidden = false;
    $("#ask").disabled = true;
    setVital("down", "Server not running");
    $("#vital-model").textContent = "—";
    $("#documents").replaceChildren(el("li", { class: "muted small", text: "Start the console server, then reload." }));
    return false;
  }
}

function readyOrOffline() {
  if (state.online) setVital("ready", "Ready");
  else setVital("down", "Server not running");
}

// "Search only this folder": every folder the engine reads, from the Library page.
function drawFolders(folders) {
  const select = $("#folder");
  const saved = store.get("console.folder") || "";
  select.replaceChildren(
    el("option", { value: "", text: "All folders" }),
    ...folders.map((folder) => el("option", { value: folder.label, text: folder.name })),
  );
  select.value = folders.some((folder) => folder.label === saved) ? saved : "";
  select.closest(".folder-pick").hidden = folders.length < 2;
  if (!select.dataset.wired) {
    select.dataset.wired = "1";
    select.addEventListener("change", () => store.set("console.folder", select.value));
  }
}

function drawTiers(tiers, fallback) {
  if (!tiers.includes(state.tier)) state.tier = fallback;
  const box = $("#tiers");
  box.replaceChildren(
    ...tiers.map((tier) => el("button", {
      type: "button",
      role: "radio",
      "aria-checked": String(tier === state.tier),
      text: tier,
      title: {
        fast: "Quickest, smallest budget",
        standard: "Balanced (default)",
        deep: "More model calls and tokens for harder questions",
        max: "The largest budget",
      }[tier],
      onclick: () => {
        state.tier = tier;
        store.set("console.tier", tier);
        for (const button of box.children) button.setAttribute("aria-checked", String(button.textContent === tier));
      },
    })),
  );
}

function drawDocuments(documents, unreadable) {
  $("#doc-count").textContent = documents.length ? String(documents.length) : "";
  $("#documents").replaceChildren(
    ...(documents.length
      ? documents.map((doc) => el("li", { title: `${doc.name} · ${formatBytes(doc.bytes)}` },
          el("span", { class: "ftype", text: doc.type.slice(0, 4) }),
          el("span", { class: "name", text: doc.name })))
      : [el("li", { class: "muted small", text: "No documents in the approved folders." })]),
  );
  const box = $("#unreadable");
  box.hidden = !unreadable.length;
  box.replaceChildren(
    el("strong", { text: `${unreadable.length} file(s) can't be searched` }),
    el("ul", {}, ...unreadable.map((item) => el("li", { text: `${item.name} (${item.reason.replaceAll("_", " ")})` }))),
  );
}

async function loadFacts() {
  try {
    const response = await fetch("/api/facts");
    if (!response.ok) throw new Error(String(response.status));
    drawFacts(await response.json());
  } catch {
    /* the status call reports an offline server */
  }
}

function drawFacts(facts) {
  $("#fact-count").textContent = facts.length ? String(facts.length) : "";
  $("#facts").replaceChildren(
    ...(facts.length
      ? facts.map((fact) => el("li", {},
          el("span", { class: "fact-id", text: `${fact.id}.` }),
          el("span", { class: "fact-text", text: fact.text, title: `Taught ${new Date(fact.created_at).toLocaleString()}` }),
          el("button", {
            class: "forget", type: "button", title: "Forget this fact", "aria-label": `Forget fact ${fact.id}`, text: "×",
            onclick: () => forgetFact(fact.id),
          })))
      : [el("li", { class: "muted small", text: "Type “remember that …” to teach a fact." })]),
  );
}

async function forgetFact(id) {
  try {
    await fetch(`/api/facts/${encodeURIComponent(id)}`, { method: "DELETE", headers: { "Content-Type": "application/json" } });
  } finally {
    loadFacts();
    loadStatus();
  }
}

function showTaught(fact) {
  $(".body-map").classList.remove("working");
  pulse("brain", "memory");
  setNode("memory", "ok");
  setTimeout(() => setNode("memory"), 900);
  setVerdict("taught", "Stored as its own source. Questions about it will cite it as “taught by you”.");
  $("#answer").replaceChildren(el("p", {}, el("b", { text: `Fact ${fact.id}: ` }), fact.text));
  drawSeal(null);
  $("#phase-text").textContent = "Remembered";
  readyOrOffline();
  loadFacts();
  loadStatus();
}

async function loadHistory() {
  try {
    const response = await fetch("/api/history?limit=40");
    const rows = await response.json();
    $("#history").replaceChildren(
      ...(rows.length
        ? rows.map((row) => el("li", {},
            el("button", {
              type: "button",
              class: row.run_id === state.current ? "current" : "",
              "data-run": row.run_id,
              onclick: () => openRun(row.run_id),
            },
            el("span", { class: `vdot v-${row.verdict || "none"}` }),
            el("span", { class: "goal", text: row.goal || "(no question)" }),
            el("span", { class: "when", text: `${timeAgo(row.started_at)}${row.profile ? ` · ${row.profile}` : ""}` }))))
        : [el("li", { class: "muted small", text: "No runs yet. Ask something." })]),
    );
  } catch {
    $("#history").replaceChildren(el("li", { class: "muted small", text: "History unavailable." }));
  }
}

async function openRun(runId) {
  if (state.source) return;
  const response = await fetch(`/api/runs/${encodeURIComponent(runId)}`);
  if (!response.ok) return;
  const payload = await response.json();
  closeRail();
  beginRun(payload.asked_as || payload.goal || "Saved run", { live: false });
  if (payload.asked_as) showResolved(payload.goal);
  resetMap();
  const counts = {};
  for (const tool of payload.tools || []) {
    const key = TOOL_NODE[tool.tool];
    if (key) counts[key] = (counts[key] || 0) + 1;
    addTimeline("tool", TOOL_LABEL[tool.tool] || tool.tool, tool.ok ? "" : "failed", tool.ms);
  }
  for (const [key, count] of Object.entries(counts)) bumpUses(key, count);
  finishRun(payload, { animate: false });
}

/* ---------------------------------------------------------------- a run */

function beginRun(question, { live }) {
  state.current = null;
  state.stats = { started: performance.now(), modelCalls: 0, toolCalls: 0, tokens: 0 };
  state.liveItems = {};
  $("#run").hidden = false;
  $("#run-question").textContent = question;
  showResolved(null);
  $("#timeline").replaceChildren();
  $("#answer").replaceChildren(el("div", { class: "skeleton" }), el("div", { class: "skeleton" }), el("div", { class: "skeleton short" }));
  $("#checks-box").hidden = true;
  $("#evidence-section").hidden = true;
  setVerdict(live ? "thinking" : "", live ? "Working through the question. Watch the map above." : "");
  drawSeal(null);
  updateStats();
  $(".body-map").classList.toggle("working", live);
}

function showResolved(text) {
  const line = $("#run-resolved");
  line.hidden = !text;
  line.replaceChildren(...(text ? [el("b", { text: "Understood as: " }), text] : []));
}

/* A conversation per tab, so follow-ups ("and the South site?") know what came before. */
function conversationId(fresh = false) {
  let id = null;
  try { id = fresh ? null : sessionStorage.getItem("conversation"); } catch { /* storage off */ }
  if (!id) {
    id = crypto.randomUUID ? crypto.randomUUID() : "10000000-1000-4000-8000-100000000000".replace(/[018]/g, (c) =>
      (c ^ (crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (c / 4)))).toString(16));
    try { sessionStorage.setItem("conversation", id); } catch { /* storage off */ }
  }
  state.conversation = id;
  return id;
}

function updateStats(final) {
  const s = state.stats;
  if (!s) return;
  const seconds = final?.duration_ms != null ? final.duration_ms / 1000 : (performance.now() - s.started) / 1000;
  const tokens = final?.tokens ?? s.tokens;
  const parts = [
    ["time", `${seconds.toFixed(1)} s`],
    ["tokens", tokens ? tokens.toLocaleString() : "—"],
    ["model calls", final ? null : s.modelCalls],
    ["tool calls", final?.tools ? final.tools.length : s.toolCalls],
  ].filter(([, value]) => value !== null && value !== undefined);
  $("#stats").replaceChildren(...parts.map(([label, value]) => el("span", {}, el("b", { text: value }), ` ${label}`)));
}

function addTimeline(kind, title, sub, ms, live = false) {
  const item = el("li", { class: `${kind}${live ? " live" : ""}` },
    ms != null ? el("span", { class: "t-ms", text: formatMs(ms) }) : null,
    el("div", { class: "t-title", text: title }),
    sub ? el("div", { class: "t-sub", text: sub }) : null);
  $("#timeline").append(item);
  item.scrollIntoView({ block: "nearest" });
  return item;
}

function settleTimeline(item, { sub, ms, bad }) {
  if (!item) return;
  item.classList.remove("live");
  if (bad) item.classList.add("bad");
  if (ms != null) item.prepend(el("span", { class: "t-ms", text: formatMs(ms) }));
  if (sub) {
    const existing = $(".t-sub", item);
    if (existing) existing.textContent = sub;
    else item.append(el("div", { class: "t-sub", text: sub }));
  }
}

function describeArguments(tool, args) {
  if (!args) return "";
  if (args.query) return `“${args.query}”`;
  if (tool === "table_calculate") {
    const where = args.where && args.where !== "{}" ? ` where ${args.where}` : "";
    return `${args.operation || ""} ${args.column || ""}${where} · ${args.relative_path || ""}`.trim();
  }
  if (args.expression) return args.expression;
  if (args.relative_path) return args.relative_path;
  return Object.values(args).join(" · ").slice(0, 140);
}

function handleEvent(event) {
  const s = state.stats;
  switch (event.type) {
    case "waiting":
      addTimeline("", "Waiting", event.message);
      break;
    case "resolved":
      showResolved(event.question);
      addTimeline("brain", "Understood the follow-up", event.question);
      break;
    case "start":
      addTimeline("", "Question received", `${event.tier} budget`);
      $("#phase-text").textContent = "Waking the brain…";
      break;
    case "model_start": {
      s.modelCalls += 1;
      const label = PHASE_LABEL[event.phase] || (event.phase.startsWith("answer") ? "Revising the answer" : event.phase.replaceAll("_", " "));
      setNode("brain", "active");
      $("#phase-text").textContent = `${label}…`;
      state.liveItems.model = addTimeline("brain", label, event.model, null, true);
      break;
    }
    case "model_end": {
      setNode("brain");
      s.tokens += (event.input_tokens || 0) + (event.output_tokens || 0);
      const tokens = event.output_tokens != null ? `${event.input_tokens ?? "?"} in · ${event.output_tokens} out` : "";
      settleTimeline(state.liveItems.model, { sub: event.ok ? tokens : `failed: ${event.error}`, ms: event.ms, bad: !event.ok });
      break;
    }
    case "tool_start": {
      s.toolCalls += 1;
      const key = TOOL_NODE[event.tool];
      if (key) { setNode(key, "active"); pulse("brain", key); }
      $("#phase-text").textContent = `${TOOL_LABEL[event.tool] || event.tool}…`;
      (state.liveItems[event.tool] ||= []).push(
        addTimeline("tool", TOOL_LABEL[event.tool] || event.tool, describeArguments(event.tool, event.arguments), null, true),
      );
      break;
    }
    case "tool_end": {
      const key = TOOL_NODE[event.tool];
      if (key) {
        setNode(key, event.ok ? "ok" : "bad");
        bumpUses(key);
        pulse(key, "brain", "back");
        setTimeout(() => setNode(key), 900);
      }
      const sub = !event.allowed ? "Blocked: no permission" : event.summary;
      settleTimeline((state.liveItems[event.tool] || []).shift(), { sub, ms: event.ms, bad: !event.ok });
      break;
    }
    case "taught":
      showTaught(event.fact);
      break;
    case "result":
      finishRun(event, { animate: true });
      break;
    case "error":
      failRun(event.message);
      break;
    default:
      break;
  }
  updateStats();
}

function ask(question) {
  if (state.source || !question.trim()) return;
  if (!state.online) { loadStatus(); return; }
  beginRun(question, { live: true });
  resetMap();
  setVital("working", "Thinking");
  $("#ask").disabled = true;
  const params = new URLSearchParams({ q: question, conversation: state.conversation || conversationId() });
  if (state.tier) params.set("tier", state.tier);
  const folder = $("#folder").value;
  if (folder) params.set("folder", folder);
  const source = new EventSource(`/api/ask?${params}`);
  state.source = source;
  const ticker = setInterval(() => updateStats(), 250);
  let finished = false;
  const stop = () => {
    clearInterval(ticker);
    source.close();
    state.source = null;
    $("#ask").disabled = false;
    $(".body-map").classList.remove("working");
  };
  source.onmessage = (message) => {
    const event = JSON.parse(message.data);
    handleEvent(event);
    if (event.type === "result" || event.type === "error" || event.type === "taught") {
      finished = true;
      stop();
    }
  };
  source.onerror = () => {
    if (!finished) {
      failRun("The connection to the console server was lost.");
      loadStatus();
    }
    stop();
  };
}

function finishRun(payload, { animate }) {
  state.current = payload.run_id;
  try { history.replaceState(null, "", `#run=${payload.run_id}`); } catch { /* file:// or sandboxed */ }
  $(".body-map").classList.remove("working");
  if (animate) {
    pulse("brain", "grader", "grade");
    setNode("grader", "active");
    setTimeout(() => setNode("grader", payload.verdict === "passed" ? "ok" : payload.verdict === "failed" ? "bad" : ""), 700);
    addTimeline("grade", "Graded", `${payload.checks.filter((c) => c.passed).length} of ${payload.checks.length} checks passed`);
  } else {
    setNode("grader", payload.verdict === "passed" ? "ok" : payload.verdict === "failed" ? "bad" : "");
  }
  map.nodes.grader.sub.textContent = payload.verdict || "no verdict";
  setVerdict(payload.verdict || "error", VERDICT_NOTE[payload.verdict] || "");
  showConfidence(payload.confidence);
  $("#phase-text").textContent = payload.verdict ? `Done · ${payload.verdict}` : "Done";
  drawSeal(payload.checks);
  drawChecks(payload.checks);
  renderAnswer(payload.answer || "", payload.citations || [], payload.evidence || [], animate);
  drawEvidence(payload.evidence || []);
  updateStats(payload);
  readyOrOffline();
  loadHistory();
}

function failRun(message) {
  setVerdict("error", message);
  $("#answer").replaceChildren(el("p", { class: "muted", text: "No answer was produced." }));
  drawSeal([]);
  $("#phase-text").textContent = "Stopped";
  readyOrOffline();
  $(".body-map").classList.remove("working");
  addTimeline("tool bad", "Stopped", message);
}

function showConfidence(confidence) {
  const box = $("#confidence");
  if (!box) return;
  box.hidden = !confidence;
  if (!confidence) return;
  box.className = `confidence ${confidence.level}`;
  box.replaceChildren(
    el("b", { text: `${confidence.level} confidence` }),
    el("span", { text: ` · ${(confidence.reasons || []).join("; ")}` }),
  );
}

function setVerdict(verdict, note) {
  const word = $("#verdict-word");
  word.className = `verdict-word ${verdict}`;
  if (verdict === "thinking" || verdict === "error" || verdict === "taught") showConfidence(null);
  word.textContent = verdict === "thinking" ? "Thinking…" : verdict === "error" ? "Error"
    : verdict === "taught" ? "Remembered" : verdict || "Saved run";
  $("#verdict-note").textContent = note;
}

/* ---------------------------------------------------------------- the seal of checks */

function drawSeal(checks) {
  const box = $("#seal");
  const size = 78, c = size / 2, radius = 32;
  const root = svg("svg", { viewBox: `0 0 ${size} ${size}` });
  const items = checks === null ? Array.from({ length: 10 }, () => null) : checks;
  const n = Math.max(items.length, 1);
  const gap = n > 1 ? 6 : 0;
  items.forEach((check, index) => {
    const start = -90 + (index * 360) / n + gap / 2;
    const end = start + 360 / n - gap;
    const path = svg("path", {
      d: arc(c, c, radius, start, end),
      class: `seg ${check === null ? "wait" : check.passed ? "pass" : check.critical ? "fail" : "soft"}`,
    });
    if (check === null) path.style.animationDelay = `${index * 0.12}s`;
    else attachTip(path, `${checkLabel(check)}${check.passed ? " ✓" : " ✗"}${check.details ? ` — ${check.details}` : ""}`);
    root.append(path);
  });
  const passed = checks ? checks.filter((check) => check.passed).length : null;
  const center = svg("text", { class: "center", x: c, y: c });
  center.textContent = checks === null ? "…" : checks.length ? `${passed}/${checks.length}` : "—";
  root.append(center);
  box.replaceChildren(root);
}

function arc(cx, cy, r, startDeg, endDeg) {
  const point = (deg) => {
    const rad = (deg * Math.PI) / 180;
    return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
  };
  const [x1, y1] = point(startDeg);
  const [x2, y2] = point(endDeg);
  const large = endDeg - startDeg > 180 ? 1 : 0;
  return `M${x1.toFixed(2)} ${y1.toFixed(2)} A${r} ${r} 0 ${large} 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
}

function checkLabel(check) {
  return CHECK_LABEL[check.name] || check.name.replaceAll("_", " ");
}

function drawChecks(checks) {
  $("#checks-box").hidden = !checks.length;
  const sorted = [...checks].sort((a, b) => Number(a.passed) - Number(b.passed));
  $("#checks").replaceChildren(...sorted.map((check) => {
    const kind = check.passed ? "pass" : check.critical ? "fail" : "soft";
    return el("li", {},
      el("span", { class: `mark ${kind}`, text: check.passed ? "✓" : "✗" }),
      el("span", { text: checkLabel(check) + (check.critical && !check.passed ? " (critical)" : "") }),
      check.details && !check.passed ? el("span", { class: "detail", text: check.details }) : null);
  }));
  $("#checks-box").open = checks.some((check) => !check.passed);
}

/* ---------------------------------------------------------------- the answer */

const INLINE = /(\*\*[^*\n]+\*\*|\[[^\[\]\n]{3,200}\])/g;
const LIST_ITEM = /^\s*([-*•]|\d+[.)])\s+/;

function renderAnswer(text, citations, evidence, animate) {
  const byLabel = new Map(citations.map((c) => [c.label, c.evidence_id]));
  const bySource = new Map();
  for (const item of evidence) if (item.cited && !bySource.has(item.source)) bySource.set(item.source, item.id);

  const inline = (line) => {
    const parts = [];
    for (const piece of line.split(INLINE)) {
      if (!piece) continue;
      if (piece.startsWith("**") && piece.endsWith("**")) {
        parts.push(el("strong", { text: piece.slice(2, -2) }));
      } else if (piece.startsWith("[") && piece.endsWith("]")) {
        const label = piece.slice(1, -1);
        const file = label.split(" (")[0];
        const id = byLabel.get(label) || bySource.get(file);
        if (id || /\.\w{2,5}\b/.test(file)) {
          const chip = el("button", { type: "button", class: "cite", text: label, onclick: () => focusEvidence(id, file) });
          attachTip(chip, () => evidence.find((item) => item.id === id)?.excerpt?.slice(0, 220) || "Show this source");
          parts.push(chip);
        } else parts.push(piece);
      } else parts.push(piece);
    }
    return parts;
  };

  const blocks = text.trim().split(/\n{2,}/).filter((block) => block.trim());
  const nodes = blocks.map((block) => {
    const lines = block.split("\n").filter((line) => line.trim());
    if (lines.length && lines.every((line) => LIST_ITEM.test(line))) {
      const ordered = /^\s*\d/.test(lines[0]);
      return el(ordered ? "ol" : "ul", {}, ...lines.map((line) => el("li", {}, ...inline(line.replace(LIST_ITEM, "")))));
    }
    const paragraph = el("p");
    lines.forEach((line, index) => {
      if (index) paragraph.append(el("br"));
      const heading = line.match(/^#{1,6}\s+(.*)$/);
      if (heading) paragraph.append(el("strong", {}, ...inline(heading[1])));
      else paragraph.append(...inline(line));
    });
    return paragraph;
  });
  if (!nodes.length) nodes.push(el("p", { class: "muted", text: "(empty answer)" }));
  if (animate && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    nodes.forEach((node, index) => {
      node.style.animation = `rise .45s ease-out ${index * 0.12}s both`;
    });
  }
  $("#answer").replaceChildren(...nodes);
}

function drawEvidence(evidence) {
  const section = $("#evidence-section");
  section.hidden = !evidence.length;
  if (!evidence.length) return;
  const anyCited = evidence.some((item) => item.cited);
  const filter = anyCited ? state.evidenceFilter : "all";
  for (const button of section.querySelectorAll(".chip-toggle")) {
    button.classList.toggle("on", button.dataset.filter === filter);
    button.onclick = () => { state.evidenceFilter = button.dataset.filter; drawEvidence(evidence); };
  }
  const shown = evidence.filter((item) => filter === "all" || item.cited);
  $("#evidence").replaceChildren(...shown.map((item) => {
    const computed = item.tool === "calculator" || item.tool === "table_calculate";
    const remembered = item.tool === "memory_recall";
    const taught = item.source_type === "taught";
    const web = (item.tool === "web_search" || remembered) && /^https?:\/\//.test(item.source || "");
    const badge = (computed ? "computed" : item.cited ? "cited" : "found")
      + (taught ? " · taught by you" : remembered ? " · remembered" : "");
    return el("article", { class: `ev${web ? " web" : ""}`, "data-id": item.id, "data-source": item.source },
      el("div", { class: "ev-top" },
        el("span", { class: `badge${computed ? " computed" : ""}`, text: web ? `${badge} · web` : badge }),
        web
          ? el("a", { class: "ev-source", text: item.source, title: item.source, href: item.source, target: "_blank", rel: "noopener noreferrer" })
          : el("span", { class: "ev-source", text: item.source, title: item.source }),
        item.open
          ? el("a", { class: "ev-loc ev-open", text: `${item.locator || "open"} ↗`, href: sourceLink(item.open), target: "_blank", rel: "noopener", title: "Open this passage in its document" })
          : item.locator ? el("span", { class: "ev-loc", text: item.locator }) : null),
      el("p", { class: "ev-text", text: item.excerpt }));
  }));
  section._evidence = evidence;
}

// The source viewer for a document passage: its lines marked, the original one click away.
function sourceLink(open) {
  const params = new URLSearchParams({ id: open.id, start: String(open.start), end: String(open.end) });
  if (open.page) params.set("page", String(open.page));
  return `source.html?${params}`;
}

function focusEvidence(id, file) {
  const section = $("#evidence-section");
  const find = () => (id && $(`.ev[data-id="${CSS.escape(id)}"]`)) || (file && $(`.ev[data-source="${CSS.escape(file)}"]`));
  let card = find();
  if (!card && section._evidence) {
    state.evidenceFilter = "all";
    drawEvidence(section._evidence);
    card = find();
  }
  if (!card) return;
  card.scrollIntoView({ behavior: "smooth", block: "center" });
  card.classList.remove("flash");
  void card.offsetWidth;
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1600);
}

/* ---------------------------------------------------------------- helpers */

function formatMs(ms) {
  if (ms == null) return "";
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

function timeAgo(iso) {
  if (!iso) return "";
  const then = new Date(iso);
  const seconds = (Date.now() - then.getTime()) / 1000;
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ago`;
  if (seconds < 172800) return "yesterday";
  return then.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function closeRail() { $("#rail").classList.remove("open"); }

function setupTheme() {
  const saved = store.get("console.theme");
  if (saved) document.documentElement.dataset.theme = saved;
  $("#theme-toggle").addEventListener("click", () => {
    const current = document.documentElement.dataset.theme
      || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    store.set("console.theme", next);
  });
}

function setupComposer() {
  const input = $("#question");
  const grow = () => { input.style.height = "auto"; input.style.height = `${Math.min(input.scrollHeight, 220)}px`; };
  input.addEventListener("input", grow);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      $("#composer").requestSubmit();
    }
  });
  $("#composer").addEventListener("submit", (event) => {
    event.preventDefault();
    ask(input.value);
    if (state.source) {
      // The question is shown above the answer; an empty box takes the next one cleanly
      // (pasting no longer lands beside the old text).
      input.value = "";
      grow();
    }
  });
  $("#new-question").addEventListener("click", () => {
    if (state.source) return;
    conversationId(true); // a new conversation: follow-ups no longer refer to earlier questions
    $("#run").hidden = true;
    resetMap();
    map.nodes.grader.sub.textContent = NODES.grader.sub;
    $("#phase-text").textContent = "Ask a question about your documents.";
    input.value = "";
    grow();
    closeRail();
    input.focus();
  });
  $("#rail-toggle").addEventListener("click", () => $("#rail").classList.toggle("open"));
  input.focus();
}

setupTheme();
drawMap();
setupComposer();
$("#retry").addEventListener("click", () => { loadStatus().then((up) => { if (up) loadHistory(); }); });
loadStatus().then((up) => {
  const linked = location.hash.match(/^#run=([0-9a-f-]{36})$/i);
  if (up && linked) openRun(linked[1]);
});
loadHistory();
loadFacts();
