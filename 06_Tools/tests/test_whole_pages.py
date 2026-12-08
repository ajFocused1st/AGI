"""A search hit on a PDF page brings the whole page, so a line further down is not lost."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agi_tools import ReadOnlyFileSearch, ReadOnlyFileSearchConfig, SearchRoot
from agi_tools import file_search
from agi_tools.file_search import ReadOnlyFileSearchInput

FILLER = [f"Operating line {n} changed by {n * 7} thousand during the year." for n in range(1, 31)]


def statement_pages(statement_lines: list[str]) -> str:
    """Extracted-PDF text, laid out as the extractor writes it (a blank line ends each page):
    a short first page, then a cash flow statement page, then notes."""
    return "\n".join(
        [
            "[Page 1]",
            "Annual report cover. Fiscal year 2024.",
            "",
            "[Page 2]",
            "Consolidated Statements of Cash Flows",
            *statement_lines,
            "",
            "[Page 3]",
            "Notes to the financial statements describe accounting policies.",
        ]
    )


class WholePageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary.name)
        self.tool = ReadOnlyFileSearch(ReadOnlyFileSearchConfig(roots=(SearchRoot(label="docs", path=self.root),)))

    def tearDown(self) -> None:
        self._temporary.cleanup()

    async def search(self, query: str):
        return (await self.tool.run(ReadOnlyFileSearchInput(query=query))).matches

    async def test_a_line_past_the_passage_comes_back_with_its_page(self) -> None:
        lines = [*FILLER, "Purchases of property and equipment (1,577)."]
        (self.root / "report.txt").write_text(statement_pages(lines), encoding="utf-8")
        matches = await self.search("consolidated statements of cash flows")
        # The short cover page and the statement page fit together, so both come whole.
        top = matches[0]
        self.assertEqual(top.location, "pages 1-2")
        self.assertIn("Consolidated Statements of Cash Flows", top.snippet)
        self.assertIn("Purchases of property and equipment (1,577).", top.snippet)
        self.assertNotIn("[Page", top.snippet)
        # The pages once, not their passages again one by one.
        self.assertEqual(sum("Operating line 9 changed" in match.snippet for match in matches), 1)

    async def test_text_without_pages_keeps_its_passages(self) -> None:
        lines = ["Consolidated Statements of Cash Flows", *FILLER, "Purchases of property and equipment (1,577)."]
        (self.root / "report.txt").write_text("\n".join(lines), encoding="utf-8")
        matches = await self.search("consolidated statements of cash flows")
        self.assertNotIn("(1,577)", matches[0].snippet)
        self.assertLess(len(matches[0].snippet), 1300)

    async def test_a_page_too_long_to_give_whole_keeps_its_passage(self) -> None:
        lines = [*FILLER * 5, "Purchases of property and equipment (1,577)."]
        (self.root / "report.txt").write_text(statement_pages(lines), encoding="utf-8")
        matches = await self.search("consolidated statements of cash flows")
        self.assertLess(len(matches[0].snippet), 1300)  # the passage, as before
        self.assertFalse(any("(1,577)" in match.snippet for match in matches[:1]))

    def test_page_bounds_follow_the_markers(self) -> None:
        lines = ["[Page 1]", "a", "b", "[Page 2]", "c"]
        self.assertEqual(file_search._page_bounds(lines, 2, 3), [(2, 3)])
        self.assertEqual(file_search._page_bounds(lines, 1, 3), [(2, 3)])  # opening on the marker
        self.assertEqual(file_search._page_bounds(lines, 2, 5), [(2, 3), (5, 5)])
        self.assertEqual(file_search._page_bounds(lines, 5, 5), [(5, 5)])
        self.assertEqual(file_search._page_bounds(["a", "b"], 1, 2), [])

    async def test_a_passage_across_two_long_pages_widens_to_the_page_holding_most_of_it(self) -> None:
        cover = [f"Cover statement {n} about the company history and its many products." for n in range(1, 30)]
        text = statement_pages([*FILLER, "Purchases of property and equipment (1,577)."])
        text = text.replace("Annual report cover. Fiscal year 2024.", "\n".join(cover))
        (self.root / "report.txt").write_text(text, encoding="utf-8")
        matches = await self.search("consolidated statements of cash flows operating line 1 changed")
        top = matches[0]
        self.assertEqual(top.location, "page 2")
        self.assertIn("(1,577)", top.snippet)


if __name__ == "__main__":
    unittest.main()
