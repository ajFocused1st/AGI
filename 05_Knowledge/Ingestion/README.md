# Ingestion

Reading each approved folder: which files the search reads, which it skips, and why (a
scanned PDF without a text layer, an unsupported type, a file over the size limit).

The reading itself is done by the search tool (`ReadOnlyFileSearch.inventory()` in
`06_Tools/Search`); the console shows it per folder on the Library page.
