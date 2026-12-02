# Research Console

A browser interface for the Operator Research Engine. It draws the agent as a body: the
model (brain) in the middle, its tools below, and the grader beside it. The web part is
live when the config turns on `web.enabled` and `BRAVE_SEARCH_API_KEY` is in the
project's `.env` file; web evidence cards link to their page. The memory part is live
when `memory.enabled` is on: it shows how many verified findings are stored, and
recalled passages are badged "remembered". Parts switched off are drawn as outlines. While a question runs, each model call and
tool call lights up its part of the map and appears in the timeline as it happens.

## Start it

From `11_Projects/OperatorResearchEngine`:

```
.venv\Scripts\python.exe -m operator_research_engine.web --config configs/real.yaml
```

It opens `http://127.0.0.1:8765/` in your browser. Use `--port` to change the port and
`--no-browser` to skip opening a window. Ollama must be running.

## What it shows

- **Live map and timeline**: each planning, searching, reading, calculating and writing step.
- **Answer** with clickable citations that jump to the passage they cite.
- **Grading seal**: one segment per check. Green passed, amber a non-critical check
  failed, red a critical one failed. Hover a segment for its details.
- **Evidence**: the cited passages, or everything the search found.
- **Memory of runs**: every saved run, reopened from its run record. A run's address
  (`#run=<id>`) can be bookmarked.
- **Budget tiers**: fast, standard, deep and max.
- **Folder picker** beside the question box: search every document folder, or only one.
- **Document Library** (`library.html`, the shelf icon): add document folders from
  anywhere on this computer, switch them on or off, remove them, see which files each one
  holds and which were skipped and why, and read all folders again after files change.
  Folders are checked before they are added (no drives, system or program folders, app
  data, or the engine's own folders); see `05_Knowledge/README.md`.
- **Engine Health** (`monitor.html`): outcomes, confidence, speed and benchmark trends.

## Safety

The server listens on this computer only and refuses requests addressed to any other host
name, so other machines and web pages cannot use it. It runs one question at a time and
only reads saved runs by their id. The engine's own permission checks and grading apply
to every question asked here, exactly as on the command line.

## Files

- `index.html`, `styles.css`, `app.js`: the page; no build step and no outside downloads.
- `library.html`, `library.css`, `library.js`: the Document Library page.
- `monitor.html`, `monitor.css`, `monitor.js`: the Engine Health page.
- The server is `operator_research_engine/web.py`; live events come from
  `operator_research_engine/observe.py`, which wraps the model and tools without changing them.
