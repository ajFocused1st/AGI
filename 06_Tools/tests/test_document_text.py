"""PDF and Word documents are searched and read through their extracted text."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from agi_contracts import ToolRequest
from agi_tools import (
    PDF_SUPPORTED,
    DocumentTextExtractor,
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    ReadOnlyFileSearchInput,
    SearchRoot,
    ToolRegistry,
)
from agi_tools import document_text
from agi_tools.document_text import clean_pdf_pages


def make_pdf(pages: list[list[str]]) -> bytes:
    """A minimal valid PDF whose pages hold the given lines as real text."""

    objects: list[bytes] = []
    page_ids = [4 + 2 * index for index in range(len(pages))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for index, lines in enumerate(pages):
        content_id = page_ids[index] + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode()
        )
        ops = ["BT", "/F1 11 Tf", "14 TL", "72 740 Td"]
        for line in lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"({escaped}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % number + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        out.write(b"%010d 00000 n \n" % offset)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref))
    return out.getvalue()


def make_docx(body_xml: str) -> bytes:
    namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    document = (
        f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{namespace}">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", document)
    return out.getvalue()


def paragraph(text: str, style: str | None = None) -> str:
    properties = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{properties}<w:r><w:t>{text}</w:t></w:r></w:p>"


def cell(text: str) -> str:
    return f"<w:tc>{paragraph(text)}</w:tc>"


HEADER = "Seed Archive Annual Report 2025"
BOOK = [
    [HEADER, "Chapter 1 Vault Conditions", "The vault holds seeds at minus eighteen", "degrees. Humidity is kept low.", "Page 1"],
    [HEADER, "The Marrow Fen collection was ex-", "panded in March with 312 new accessions.", "Page 2"],
    [HEADER, "Cold room B failed for six hours in July.", "Page 3"],
]


class PdfCleanupTests(unittest.TestCase):
    def test_headers_footers_dropped_hyphens_rejoined_pages_marked(self) -> None:
        text = clean_pdf_pages(["\n".join(lines) for lines in BOOK])

        self.assertNotIn(HEADER, text)
        self.assertNotIn("\nPage 2\n", text)  # a repeated page footer
        self.assertIn("The Marrow Fen collection was expanded in March", text)
        self.assertIn("[Page 1]\nChapter 1 Vault Conditions", text)
        self.assertIn("[Page 3]\nCold room B failed", text)

    def test_compound_word_with_capital_after_break_is_kept_apart(self) -> None:
        text = clean_pdf_pages(["Mid-\nAtlantic shipping lanes."])
        self.assertIn("Mid-\nAtlantic", text)


class LocateTests(unittest.TestCase):
    LINES = ["[Page 1]", "a", "b", "", "[Page 2]", "c", "d", "", "[Page 3]", "e"]

    def test_pdf_lines_give_the_page_or_page_range(self) -> None:
        locate = document_text.locate
        self.assertEqual(locate(self.LINES, 2, 3), "page 1")
        self.assertEqual(locate(self.LINES, 5, 7), "page 2")  # opens on its page marker
        self.assertEqual(locate(self.LINES, 6, 10), "pages 2-3")

    def test_spreadsheet_lines_give_sheet_and_rows(self) -> None:
        lines = ["## Sheet: Items", "Columns: A | B", "Row 7 | A: x", "Row 8 | A: y"]
        self.assertEqual(document_text.locate(lines, 3, 4), "sheet Items, rows 7-8")
        self.assertEqual(document_text.locate(lines, 3, 3), "sheet Items, row 7")

    def test_plain_text_has_no_location(self) -> None:
        self.assertIsNone(document_text.locate(["plain", "text"], 1, 2))


class WordExtractionTests(unittest.TestCase):
    def test_paragraphs_headings_and_table_rows(self) -> None:
        raw = make_docx(
            paragraph("Staff Handbook", "Title")
            + paragraph("Leave", "Heading2")
            + paragraph("Staff receive 25 days of leave.")
            + "<w:tbl><w:tr>" + cell("Grade") + cell("Days") + "</w:tr>"
            + "<w:tr>" + cell("Senior") + cell("30") + "</w:tr></w:tbl>"
        )
        text = document_text.extract_text(".docx", raw)

        self.assertIn("# Staff Handbook", text)
        self.assertIn("## Leave", text)
        self.assertIn("Staff receive 25 days of leave.", text)
        self.assertIn("Senior | 30", text)

    def test_damaged_word_file_is_not_text(self) -> None:
        with self.assertRaises(document_text.Unreadable) as caught:
            document_text.extract_text(".docx", b"PK not really a zip")
        self.assertEqual(caught.exception.reason, "not_text")


def make_xlsx() -> bytes:
    import openpyxl

    workbook = openpyxl.Workbook()
    items = workbook.active
    items.title = "Items"
    items["B2"] = "Depot Stock Inventory"
    items["B3"] = "Prepared by: R. Vale"
    items.merge_cells("F5:G5")
    items["F5"] = "Stock"
    for column, name in enumerate(["Code", "Name", "Site", "Price", "Qty", "Reorder"], start=2):
        items.cell(row=6, column=column, value=name)
    rows = [
        ("K-1", "Rotor 160", "North", "$34.50", 42, 15),
        ("K-2", "Rotor 180", "North", 38.0, "12 units", 10),
        None,
        ("Subtotal", None, None, None, 54, None),
    ]
    for offset, row in enumerate(rows):
        if row is None:
            continue
        for column, value in enumerate(row, start=2):
            if value is not None:
                items.cell(row=7 + offset, column=column, value=value)
    hidden = workbook.create_sheet("lookup")
    hidden["A1"] = "Secret dropdown value"
    hidden.sheet_state = "hidden"
    out = io.BytesIO()
    workbook.save(out)
    return out.getvalue()


@unittest.skipUnless(document_text.XLSX_SUPPORTED, "openpyxl is not installed")
class SpreadsheetExtractionTests(unittest.TestCase):
    def test_each_row_is_one_line_that_names_its_columns(self) -> None:
        text = document_text.extract_text(".xlsx", make_xlsx())

        self.assertIn("## Sheet: Items", text)
        self.assertIn("Depot Stock Inventory", text)  # the title above the table is kept
        self.assertIn("Columns: Code | Name | Site | Price | Qty | Reorder", text)
        self.assertIn(
            "Row 7 | Code: K-1 | Name: Rotor 160 | Site: North | Price: $34.50 | Qty: 42 | Reorder: 15",
            text,
        )
        # A whole-number float shows as an integer; text in a number column is kept as typed.
        self.assertIn("Row 8 | Code: K-2 | Name: Rotor 180 | Site: North | Price: 38 | Qty: 12 units", text)
        self.assertIn("Row 10 | Code: Subtotal | Qty: 54", text)

    def test_hidden_sheets_are_left_out(self) -> None:
        self.assertNotIn("Secret dropdown value", document_text.extract_text(".xlsx", make_xlsx()))

    def test_damaged_workbook_is_not_text(self) -> None:
        with self.assertRaises(document_text.Unreadable) as caught:
            document_text.extract_text(".xlsx", b"PK not a workbook")
        self.assertEqual(caught.exception.reason, "not_text")


class HtmlExtractionTests(unittest.TestCase):
    PAGE = (
        "<!DOCTYPE html><html><head><title>Site Board</title><style>td { color: red; }</style></head>"
        "<body><nav><a href='#a'>Home</a></nav><h1>Status</h1>"
        "<table><tr><th>Site</th><th>Status</th></tr><tr><td>Eastgate</td><td><b>Limited</b> Access</td></tr></table>"
        "<p>Counter open until 4:00&nbsp;PM &amp; later on Fridays.</p>"
        "<script>const fake = 'Eastgate is Condemned';</script></body></html>"
    )

    def test_visible_text_only_with_headings_and_table_rows(self) -> None:
        text = document_text.extract_text(".html", self.PAGE.encode())

        self.assertIn("# Site Board", text)
        self.assertIn("# Status", text)
        self.assertIn("Site | Status", text)
        self.assertIn("Eastgate | Limited Access", text)
        self.assertIn("Counter open until 4:00 PM & later on Fridays.", text)
        self.assertNotIn("Condemned", text)
        self.assertNotIn("color: red", text)

    def test_page_with_nothing_visible_is_not_text(self) -> None:
        with self.assertRaises(document_text.Unreadable):
            document_text.extract_text(".html", b"<html><script>var x = 1;</script></html>")


@unittest.skipUnless(PDF_SUPPORTED, "pypdf is not installed")
class PdfSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self._cache = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        (self.root / "report.pdf").write_bytes(make_pdf(BOOK))
        (self.root / "scan.pdf").write_bytes(make_pdf([[], []]))
        (self.root / "handbook.docx").write_bytes(
            make_docx(paragraph("Staff receive 25 days of annual leave."))
        )
        self.roots = (SearchRoot(label="documents1", path=self.root),)
        self.extractor = DocumentTextExtractor(cache_dir=Path(self._cache.name))
        self.search = ReadOnlyFileSearch(
            ReadOnlyFileSearchConfig(roots=self.roots), extractor=self.extractor
        )

    def tearDown(self) -> None:
        self._directory.cleanup()
        self._cache.cleanup()

    async def test_pdf_passage_is_found_with_its_page(self) -> None:
        output = await self.search.run(ReadOnlyFileSearchInput(query="Marrow Fen accessions"))

        top = output.matches[0]
        self.assertEqual(top.relative_path, "report.pdf")
        self.assertIn("expanded in March with 312 new accessions", top.snippet)
        self.assertIn("[Page 2]", top.snippet)
        # The three short pages form one passage, so it spans all of them.
        self.assertEqual(top.location, "pages 1-3")

    async def test_word_document_is_searched(self) -> None:
        output = await self.search.run(ReadOnlyFileSearchInput(query="annual leave days"))
        self.assertEqual(output.matches[0].relative_path, "handbook.docx")

    async def test_scanned_pdf_is_reported_not_guessed(self) -> None:
        output = await self.search.run(ReadOnlyFileSearchInput(query="anything"))
        reasons = {item.relative_path: item.reason for item in output.skipped_files}
        self.assertEqual(reasons, {"scan.pdf": "no_text_layer"})

    async def test_extracted_once_then_reused_by_search_reader_and_next_process(self) -> None:
        with patch.object(document_text, "extract_text", wraps=document_text.extract_text) as spy:
            await self.search.run(ReadOnlyFileSearchInput(query="cold room"))
            calls_after_first = spy.call_count
            await self.search.run(ReadOnlyFileSearchInput(query="vault humidity"))

            registry = ToolRegistry()
            registry.register(
                ReadOnlyFileReader(ReadOnlyFileReaderConfig(roots=self.roots), extractor=self.extractor)
            )
            _, result = await registry.execute(
                ToolRequest(
                    tool_name="read_only_file_reader",
                    arguments={"root_label": "documents1", "relative_path": "report.pdf"},
                ),
                granted_permissions={"filesystem.read.readonly"},
            )
            self.assertEqual(spy.call_count, calls_after_first)

            # A new process (new extractor, same cache folder) extracts nothing: the text,
            # and the scan's "no text layer" result, both come from the disk cache.
            fresh = ReadOnlyFileSearch(
                ReadOnlyFileSearchConfig(roots=self.roots),
                extractor=DocumentTextExtractor(cache_dir=Path(self._cache.name)),
            )
            before = spy.call_count
            fresh_output = await fresh.run(ReadOnlyFileSearchInput(query="cold room"))
            self.assertEqual(spy.call_count, before)
            self.assertEqual(
                {item.relative_path: item.reason for item in fresh_output.skipped_files},
                {"scan.pdf": "no_text_layer"},
            )

        self.assertTrue(result.success, result.error)
        self.assertIn("Cold room B failed for six hours in July.", result.output["content"])


if __name__ == "__main__":
    unittest.main()
