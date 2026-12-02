# Memory

Owns memory contracts, retrieval behavior, retention policies, and tests.

## Verified findings (`agi_memory`)

The first memory keeps **evidence, not conclusions**.

- **What is stored.** When an answer passes grading, the document and web passages it
  cited are saved with the question, in `C:\AGI_Runtime\memory\findings.sqlite3`
  (outside the workspace). Calculations are not stored; they are recomputed.
- **How it is used.** Before searching, the engine calls `memory_recall` with the new
  question. Past findings about the same subject are matched by their question and
  passage words. Their passages return as ordinary evidence, keeping their original
  source, so the grader checks them exactly like a fresh search result.
- **Re-checked before use.** A document passage is offered only while its file is
  unchanged (same SHA-256 as when it was cited). A web result expires after
  `memory.max_web_age_days` (30 by default). Everything else is dropped and counted.
- **Switching it on.** `memory.enabled: true` in the project config, and `memory_recall`
  (permission `memory.read`) in the agent profile. Benchmark profiles leave it out, so
  scores never depend on earlier runs.

`FindingStore.forget(id)` removes a finding; `recent()` lists them.
