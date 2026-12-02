"""CSV and TSV files are read as labelled table rows, so table maths works on them too."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from agi_contracts import ToolRequest
from agi_tools import (
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    SearchRoot,
    TableCalculate,
    TableCalculateInput,
    ToolRegistry,
)
from agi_tools.document_text import Unreadable, extract_text

STOCK_CSV = (
    "Code,Category,Site,Unit Price,Qty on Hand\n"
    "P-1,Pumps,North,$40.00,10\n"
    "P-2,Pumps,South,$55.50,7\n"
    'V-1,Valves,North,"$1,212.25",30\n'
    "\n"
    "H-1,Hoses,North,$3.00,200\n"
)


class CsvExtractionTests(unittest.TestCase):
    def test_each_row_names_its_columns(self) -> None:
        text = extract_text(".csv", STOCK_CSV.encode("utf-8"))
        lines = text.splitlines()
        self.assertEqual(lines[0], "## Sheet: CSV")
        self.assertEqual(lines[1], "Columns: Code | Category | Site | Unit Price | Qty on Hand")
        self.assertIn(
            "Row 4 | Code: V-1 | Category: Valves | Site: North | Unit Price: $1,212.25 | Qty on Hand: 30",
            lines,
        )
        self.assertIn("Row 6 | Code: H-1", text)  # blank lines skipped, row numbers kept

    def test_a_two_column_file_still_gets_labels(self) -> None:
        text = extract_text(".csv", b"Name,Phone\nRiver Supply,555-0101\n")
        self.assertIn("Row 2 | Name: River Supply | Phone: 555-0101", text)

    def test_semicolons_tabs_and_windows_encoding(self) -> None:
        semicolon = extract_text(".csv", "Item;Price\nCafé cup;4\n".encode("cp1252"))
        self.assertIn("Row 2 | Item: Café cup | Price: 4", semicolon)
        tab = extract_text(".tsv", b"Item\tPrice\nLamp\t12\n")
        self.assertIn("Row 2 | Item: Lamp | Price: 12", tab)

    def test_byte_order_mark_is_not_part_of_the_first_column(self) -> None:
        text = extract_text(".csv", "﻿Code,Qty\nA-1,5\n".encode("utf-8"))
        self.assertIn("Row 2 | Code: A-1 | Qty: 5", text)

    def test_a_first_row_of_numbers_is_data_not_a_header(self) -> None:
        text = extract_text(".csv", b"1,2\n3,4\n")
        self.assertNotIn("Columns:", text)
        self.assertIn("1 | 2", text)

    def test_empty_or_binary_files_are_not_text(self) -> None:
        for raw in (b"", b"\n\n", b"PK\x00\x03binary"):
            with self.assertRaises(Unreadable):
                extract_text(".csv", raw)


class CsvToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        root = Path(self._directory.name)
        (root / "stock.csv").write_text(STOCK_CSV, encoding="utf-8")
        self.roots = (SearchRoot(label="documents1", path=root),)
        self.reader = ReadOnlyFileReader(ReadOnlyFileReaderConfig(roots=self.roots))

    def tearDown(self) -> None:
        self._directory.cleanup()

    def test_table_maths_sums_a_csv_column(self) -> None:
        tool = TableCalculate(self.reader)
        out = asyncio.run(
            tool.run(
                TableCalculateInput.model_validate(
                    {
                        "root_label": "documents1",
                        "relative_path": "stock.csv",
                        "operation": "sum",
                        "column": "qty on hand",
                        "where": {"site": ["North"]},
                    }
                )
            )
        )
        self.assertEqual(out.value, 240)

    def test_counting_by_a_text_column_counts_the_rows(self) -> None:
        tool = TableCalculate(self.reader)
        out = asyncio.run(
            tool.run(
                TableCalculateInput.model_validate(
                    {
                        "root_label": "documents1",
                        "relative_path": "stock.csv",
                        "operation": "count",
                        "column": "Code",
                        "where": {"Site": ["North"]},
                    }
                )
            )
        )
        self.assertEqual(out.value, 3)
        self.assertIn("Count = 3", out.summary)

    def test_a_search_passage_from_a_csv_says_what_each_value_is(self) -> None:
        registry = ToolRegistry()
        registry.register(ReadOnlyFileSearch(ReadOnlyFileSearchConfig(roots=self.roots)))
        _, result = asyncio.run(
            registry.execute(
                ToolRequest(tool_name="read_only_file_search", arguments={"query": "Hoses quantity on hand"}),
                granted_permissions={"filesystem.search.readonly"},
            )
        )
        self.assertTrue(result.success, result.error)
        snippets = " ".join(match["snippet"] for match in result.output["matches"])
        self.assertIn("Code: H-1 | Category: Hoses", snippets)
        self.assertIn("Qty on Hand: 200", snippets)


if __name__ == "__main__":
    unittest.main()
