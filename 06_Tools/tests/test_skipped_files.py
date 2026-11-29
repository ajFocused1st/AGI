"""Documents the search cannot read are reported by name and reason, never dropped silently.

A text file saved by an older Windows program (cp1252) is read rather than skipped.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agi_contracts import ToolRequest
from agi_tools import (
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    ReadOnlyFileSearchInput,
    SearchRoot,
    ToolRegistry,
)


class SkippedFileTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        (self.root / "notes.md").write_text("Atlas launched in March.\n", encoding="utf-8")
        # "café" and a curly quote as Windows-1252 bytes: not valid UTF-8.
        (self.root / "legacy.txt").write_bytes("Atlas caf\xe9 budget ’approved’.\n".encode("cp1252"))
        (self.root / "photo.png").write_bytes(b"PNG image Atlas")
        # Claims to be a PDF but is not one: reported as unreadable, not as unsupported.
        (self.root / "report.pdf").write_bytes(b"%PDF-1.7 Atlas")
        (self.root / "big.txt").write_text("Atlas " * 400, encoding="utf-8")
        # 0x81 is undefined in cp1252 and invalid UTF-8; no NUL byte.
        (self.root / "garbled.txt").write_bytes(b"Atlas \x81\x81\x81 data")
        (self.root / "nul.txt").write_bytes(b"Atlas\x00binary")
        (self.root / ".private.md").write_text("Atlas hidden", encoding="utf-8")
        (self.root / "credentials.json").write_text('{"Atlas": "secret"}', encoding="utf-8")
        self.roots = (SearchRoot(label="documents1", path=self.root),)
        self.search = ReadOnlyFileSearch(
            ReadOnlyFileSearchConfig(roots=self.roots, max_file_size_bytes=1_024)
        )

    def tearDown(self) -> None:
        self._directory.cleanup()

    async def test_skipped_documents_are_named_with_a_reason(self) -> None:
        output = await self.search.run(ReadOnlyFileSearchInput(query="Atlas"))

        reasons = {item.relative_path: item.reason for item in output.skipped_files}
        self.assertEqual(
            reasons,
            {
                "big.txt": "too_large",
                "garbled.txt": "not_text",
                "nul.txt": "not_text",
                "photo.png": "unsupported_type",
                "report.pdf": "not_text",
            },
        )
        # Hidden and sensitive entries are still skipped, counted, and never named.
        self.assertNotIn(".private.md", reasons)
        self.assertNotIn("credentials.json", reasons)
        self.assertGreaterEqual(output.skipped_entries, 6)
        self.assertEqual(self.search.unreadable_files(), output.skipped_files)

    async def test_windows_1252_text_is_searched_and_readable(self) -> None:
        output = await self.search.run(ReadOnlyFileSearchInput(query="budget approved"))

        legacy = [match for match in output.matches if match.relative_path == "legacy.txt"]
        self.assertTrue(legacy)
        self.assertIn("café", legacy[0].snippet)
        self.assertIn("’approved’", legacy[0].snippet)

        registry = ToolRegistry()
        registry.register(ReadOnlyFileReader(ReadOnlyFileReaderConfig(roots=self.roots)))
        _, result = await registry.execute(
            ToolRequest(
                tool_name="read_only_file_reader",
                arguments={"root_label": "documents1", "relative_path": "legacy.txt"},
            ),
            granted_permissions={"filesystem.read.readonly"},
        )
        self.assertTrue(result.success, result.error)
        self.assertIn("café", str(result.output))


if __name__ == "__main__":
    unittest.main()
