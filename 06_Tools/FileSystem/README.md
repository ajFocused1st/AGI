# FileSystem

`agi_filesystem`: safe, read-only access to approved folders.

- [access.py](src/agi_filesystem/access.py): which files a tool may touch - approved folders (`SearchRoot`), readable types, and what is always off-limits (secrets, keys, version-control folders).
- [file_reader.py](src/agi_filesystem/file_reader.py): `read_only_file_reader` - reads a stretch of one file, with page and row locations.
- [document_text.py](src/agi_filesystem/document_text.py): PDF, Word, Excel, CSV/TSV and HTML as text (cached by file hash).
- [table_rows.py](src/agi_filesystem/table_rows.py): spreadsheet text as rows, and which rows a question names.
