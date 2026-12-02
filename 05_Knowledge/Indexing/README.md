# Indexing

The stored copies behind the search: extracted PDF and Word text (cached by file hash) and
meaning vectors for passages (cached by text). Both live in `06_Tools` and are kept under
`<runtime_root>/cache`. "Read all folders again" on the Library page rebuilds the engine,
which reads new and changed files and reuses cached ones.

Planned: showing cache size and age per folder, and a full rebuild button.
