# Monitoring

Defines observability configuration; generated telemetry belongs in C:\AGI_Runtime.

## Engine Health (`agi_monitoring` + `17_UI/ResearchConsole/monitor.html`)

Reads the engine's own records and shows how the body has been doing:

- **Run logs** (`<runtime_root>/logs/*/run.json`): questions, how each was graded
  (passed / partial / failed), confidence (high / medium / low), time per question, tools
  used, and the failed or low-confidence runs that need attention. Logs are summarised once
  and re-read only when they change (`RunLogReader`); at most the 2,000 most recent.
- **Benchmark results** (`<runtime_root>/answer_keys/*/*/`): recent scores per test set, and
  calibration from the latest run of each - how often each confidence level was actually
  right. Only benchmarks know the right answer, so this is where "high" is shown to be
  trustworthy or not.

Scope: **Your questions** are runs made with the console's own profile (`profile_path` in the
config); **Benchmarks** are every other profile.

Open it from the console header (the pulse icon), or `http://127.0.0.1:8765/monitor.html`
(`?days=7|30|90|3650&scope=mine|benchmarks|all` opens a given view). API:
`GET /api/monitoring?days=30&scope=mine`.
