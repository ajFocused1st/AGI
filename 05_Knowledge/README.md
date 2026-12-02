# Knowledge

What the body knows from documents: which folders it may read, what it read in them, and
which of them one question may use. The package is `agi_knowledge` ([src/agi_knowledge](src/agi_knowledge/)).

| Folder | Holds | Built |
|---|---|---|
| [Sources](Sources/) | The library of approved document folders and the rules a folder must pass | Yes: `agi_knowledge.sources` |
| [Ingestion](Ingestion/) | Reading each folder: files read, files skipped and why | Yes: `ReadOnlyFileSearch.inventory()` in 06_Tools/Search, shown on the Library page |
| [Retrieval](Retrieval/) | Limiting one question to one folder | Yes: `agi_filesystem.access.search_scope`, honoured by search, reader, table maths and memory recall |
| [Indexing](Indexing/) | Stored text and meaning vectors behind the search | Lives in 06_Tools (extraction cache, embedding cache); rebuilt by "Read all folders again" |
| [Citations](Citations/) | Opening a cited file at the cited page or lines | Not built yet |
| [Evaluation](Evaluation/) | Per-folder health: readable files, answers, confidence | Not built yet |

## How a folder gets in

Only the user adds folders, on the console's **Library** page (`library.html`). A model
cannot: no tool takes a folder, and file tools only accept root labels the host set up.

A folder is refused when it is a whole drive, the whole user folder, Windows, Program Files,
ProgramData or AppData, the engine's runtime folder or code folders, a network share, or
when it overlaps a folder already in the library or the config. Inside every folder the
file rules of `agi_filesystem.access` still apply: no secrets, keys, hidden or oversized files.

The list is saved at `<runtime_root>/library/sources.json`, outside the workspace.

## How it reaches the engine

`build_engine(settings, library=...)` adds each enabled library folder as a search root with
its own stable label (e.g. `contracts`), next to the config's `documents1`, ... The console
rebuilds the engine after every change; new and changed files are read and embedded then,
unchanged ones come from the caches.

A question limited to one folder (`engine.research(goal, scope="contracts")`, or the folder
picker beside the question box) runs inside `search_scope({"contracts"})`: every file tool
treats other folders as unknown, and memory recall skips passages from them.

## Tests

```powershell
python -m unittest discover -s C:\AGI\05_Knowledge\tests -v
```
