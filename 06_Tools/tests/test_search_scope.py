"""A question limited to one folder reads only that folder, whichever file tool it uses."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from agi_tools import (
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    ReadOnlyFileReaderInput,
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    ReadOnlyFileSearchInput,
    SearchRoot,
    ToolInputError,
    in_scope,
    search_scope,
)


class SearchScopeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._base = tempfile.TemporaryDirectory()
        base = Path(self._base.name)
        (base / "ferry").mkdir()
        (base / "contracts").mkdir()
        (base / "ferry" / "fleet.md").write_text("The Morrow Bell has 62 seats.\n", encoding="utf-8")
        (base / "contracts" / "lease.md").write_text("The Morrow lease runs until 2030.\n", encoding="utf-8")
        self.roots = (
            SearchRoot(label="ferry", path=base / "ferry"),
            SearchRoot(label="contracts", path=base / "contracts"),
        )
        self.search = ReadOnlyFileSearch(ReadOnlyFileSearchConfig(roots=self.roots))
        self.reader = ReadOnlyFileReader(ReadOnlyFileReaderConfig(roots=self.roots))

    def tearDown(self) -> None:
        self._base.cleanup()

    def found(self) -> set[str]:
        output = asyncio.run(self.search.run(ReadOnlyFileSearchInput(query="Morrow")))
        return {match.root_label for match in output.matches}

    def test_without_a_scope_every_folder_is_searched(self) -> None:
        self.assertEqual(self.found(), {"ferry", "contracts"})
        self.assertTrue(in_scope("contracts"))

    def test_a_scope_limits_the_search_and_ends_with_the_block(self) -> None:
        with search_scope({"ferry"}):
            self.assertEqual(self.found(), {"ferry"})
            self.assertFalse(in_scope("contracts"))
        self.assertEqual(self.found(), {"ferry", "contracts"})

    def test_the_reader_treats_an_out_of_scope_folder_as_unknown(self) -> None:
        request = ReadOnlyFileReaderInput(root_label="contracts", relative_path="lease.md")
        with search_scope({"ferry"}):
            self.assertTrue(self.reader.preflight(request))
            with self.assertRaises(ToolInputError):
                asyncio.run(self.reader.run(request))
        self.assertEqual(self.reader.preflight(request), [])

    def test_the_inventory_lists_each_folders_files(self) -> None:
        inventory = self.search.inventory()
        self.assertEqual(inventory["ferry"]["read"], ["fleet.md"])
        self.assertEqual(inventory["contracts"]["read"], ["lease.md"])


if __name__ == "__main__":
    unittest.main()
