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

## Conversation follow-ups (working memory)

`Conversation` keeps the last four questions and answers of one conversation, in memory
only (never on disk). When a new question leans on an earlier one ("and what about the
South site?", "when was it installed?"), the plugged-in model rewrites it to stand alone
(`agi_agent_runtime.resolve_follow_up`, phase `resolve`) before anything is searched.
The rewrite only says what the question refers to; the rewritten question is then
researched and graded like any other, so an earlier answer is never trusted as a fact.
Questions with no referring words cost no extra model call.

- Console: one conversation per browser tab; **New** starts a fresh one. The page shows
  "Understood as: …" under a rewritten question.
- Command line (interactive mode): follow-ups work in one session; type `new` to reset.

## Facts you teach it

"remember that my main site is North" (also "remember: …") stores a fact in the same
SQLite file. A later question about the same subject recalls it through `memory_recall`
as its own source, **Taught by you (fact N)**, and the grader checks the answer against
it like any passage. Facts are never copied into verified findings, so forgetting a fact
removes it completely.

- Console: type "remember that …" in the question box; the rail lists the facts, with ×
  to forget one. Requests from other web pages are refused.
- Command line: `remember that …`, `facts` to list, `forget fact 3` to remove one.
