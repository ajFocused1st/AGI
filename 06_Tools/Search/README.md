# Search

`agi_search`: finding passages in the approved folders.

- [file_search.py](src/agi_search/file_search.py): `read_only_file_search` - ranks passages by wording (and spreadsheet rows by the cell values a question names) and returns cited snippets with their file hash and line bounds.
- [semantic.py](src/agi_search/semantic.py): meaning-based ranking with an installed Ollama embedding model (`nomic-embed-text`), cached on disk.

Remembered findings are recalled by `04_Memory` (`memory_recall`); when to search (the first search, correction and item-code lookups, the web fallback) is decided by the runtime in `02_Agents/Runtime`.
