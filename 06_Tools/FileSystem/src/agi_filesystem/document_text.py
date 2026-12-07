"""Plain text from PDF, Word, Excel and HTML documents, so the search and reader can use them.

Extraction is slow for a large PDF (a 700-page textbook takes ~25 s), so results are kept
in memory for the process and, when a cache folder is configured, on disk keyed by the
file's SHA-256. Searches then read cached text and stay inside their time limit.

PDF text is cleaned conservatively: words hyphenated across a line break are rejoined,
lines repeated at the top or bottom of many pages (running headers, page footers) are
dropped, and each page starts with a ``[Page N]`` line (N is the PDF viewer's page
number) so answers can cite a page. A PDF with no text layer (a scan) is reported, never
guessed at: reading it needs OCR.

Spreadsheets (openpyxl, optional) become one line per row that repeats the column names
("Row 7 | Item Code: BRK-101 | Unit Price: $34.50"), so a passage cut from the middle of a
table still says what each value is. Hidden sheets are skipped. CSV and TSV files are
read the same way, as one sheet named "CSV" whose first row names the columns. HTML
keeps only what a reader sees: no scripts, styles or markup; headings become "#" lines
and table rows become "cell | cell" lines.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import html.parser
import io
import json
import logging
import re
import threading
import zipfile
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree

try:  # Optional: without pypdf, PDFs are reported as an unsupported type.
    import pypdf
except ImportError:  # pragma: no cover - depends on the environment
    pypdf = None  # type: ignore[assignment]

try:  # Optional: without openpyxl, Excel workbooks are reported as an unsupported type.
    import openpyxl
except ImportError:  # pragma: no cover - depends on the environment
    openpyxl = None  # type: ignore[assignment]

PDF_SUPPORTED = pypdf is not None
XLSX_SUPPORTED = openpyxl is not None
EXTRACTED_EXTENSIONS = frozenset(
    {
        ".csv",
        ".docx",
        ".htm",
        ".html",
        *({".pdf"} if PDF_SUPPORTED else set()),
        *({".xlsx"} if XLSX_SUPPORTED else set()),
        ".tsv",
    }
)

# Bounds on what one document may expand to.
MAX_DOCUMENT_BYTES = 104_857_600  # 100 MB on disk
MAX_EXTRACTED_CHARS = 8_000_000
MAX_PDF_PAGES = 3_000
MAX_DOCX_XML_BYTES = 52_428_800  # uncompressed word/document.xml
MAX_SHEET_CELLS = 2_000_000  # cells scanned per workbook, empty ones included
_CACHE_VERSION = 1
# Extracted texts kept in memory, by total characters rather than a document count: a folder
# of 45 annual reports (about 28M characters) must not be re-read from disk on every search.
_MEMORY_CHARS = 128_000_000

ExtractionFailure = Literal["not_text", "no_text_layer", "too_large"]
_FAILURES = frozenset({"not_text", "no_text_layer", "too_large"})
# Text and the SHA-256 of the file bytes, or why the document has no text.
Extraction = tuple[str, str] | ExtractionFailure

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_HYPHEN_BREAK = re.compile(r"[A-Za-z]-$")
_DIGITS = re.compile(r"\d+")

logging.getLogger("pypdf").setLevel(logging.ERROR)


class DocumentTextExtractor:
    """Extracts and caches document text; safe to share between tools and threads.

    A document with no text (a scan, a damaged file) is cached with its reason too, so
    it is not extracted again on every search.
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir
        self._memory: OrderedDict[tuple[str, int, int], Extraction] = OrderedDict()
        self._lock = threading.Lock()
        self._memory_chars = 0

    def remembered(self, path: Path, size: int, mtime_ns: int) -> Extraction | None:
        """What this session already extracted for this exact file version, if anything."""

        with self._lock:
            key = (str(path), size, mtime_ns)
            if key in self._memory:
                self._memory.move_to_end(key)
                return self._memory[key]
        return None

    def extract(self, path: Path, raw: bytes, *, size: int, mtime_ns: int) -> Extraction:
        """The document's text and the SHA-256 of its bytes, or why it has none."""

        digest = hashlib.sha256(raw).hexdigest()
        stored = self._from_disk(digest)
        if stored is None:
            try:
                stored = extract_text(path.suffix.casefold(), raw)
            except Unreadable as exc:
                stored = exc.reason
                self._to_disk(digest, {"reason": stored})
            else:
                self._to_disk(digest, {"text": stored})
        result: Extraction = stored if stored in _FAILURES else (stored, digest)
        with self._lock:
            key = (str(path), size, mtime_ns)
            if key in self._memory:
                self._memory_chars -= _chars(self._memory.pop(key))
            self._memory[key] = result
            self._memory_chars += _chars(result)
            # The newest entry always stays, even one larger than the whole budget.
            while self._memory_chars > _MEMORY_CHARS and len(self._memory) > 1:
                self._memory_chars -= _chars(self._memory.popitem(last=False)[1])
        return result

    def _cache_file(self, digest: str) -> Path | None:
        return self._cache_dir / f"text-{digest}.json" if self._cache_dir is not None else None

    def _from_disk(self, digest: str) -> str | None:
        """Cached text, or a cached failure reason; None when nothing usable is cached."""

        cache_file = self._cache_file(digest)
        if cache_file is None or not cache_file.is_file():
            return None
        try:
            stored = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(stored, dict) or stored.get("version") != _CACHE_VERSION:
            return None
        if stored.get("reason") in _FAILURES:
            return stored["reason"]
        text = stored.get("text")
        # Extracted text always ends with a newline, so it can never equal a reason.
        return text if isinstance(text, str) and text.endswith("\n") else None

    def _to_disk(self, digest: str, entry: dict[str, str]) -> None:
        cache_file = self._cache_file(digest)
        if cache_file is None:
            return
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_file.with_suffix(".tmp")
            temporary.write_text(
                json.dumps({"version": _CACHE_VERSION, **entry}, ensure_ascii=False),
                encoding="utf-8",
            )
            temporary.replace(cache_file)
        except OSError:
            pass  # the cache is an optimisation; extraction still succeeded


_PAGE_MARKER = re.compile(r"^\[Page (\d+)\]$")
_SHEET_MARKER = re.compile(r"^## Sheet: (.+)$")
_ROW_LINE = re.compile(r"^Row (\d+) \| ")


def locate(lines: list[str], line_start: int, line_end: int) -> str | None:
    """Where 1-based lines start..end sit, as a person would cite it, if the text says.

    Extracted PDFs mark pages ("[Page 355]"), so a passage is on "page 355" or "pages
    355-356"; extracted spreadsheets mark sheets and rows ("sheet Items, rows 9-19").
    Plain text has neither, and gets None (its line numbers stay the locator).
    """

    start = max(line_start, 1)
    end = max(min(line_end, len(lines)), start)
    page_at_start = sheet = None
    pages: list[int] = []
    for number, line in enumerate(lines[:end], start=1):
        marker = _PAGE_MARKER.match(line)
        if marker:
            if number <= start:  # a passage opening on "[Page N]" starts on page N
                page_at_start = int(marker.group(1))
            else:
                pages.append(int(marker.group(1)))
            continue
        sheet_marker = _SHEET_MARKER.match(line)
        if sheet_marker:
            sheet = sheet_marker.group(1).strip()
    if page_at_start is not None or pages:
        first = page_at_start if page_at_start is not None else pages[0]
        last = pages[-1] if pages else first
        return f"page {first}" if first == last else f"pages {first}-{last}"
    if sheet is not None:
        rows = [int(m.group(1)) for line in lines[start - 1 : end] if (m := _ROW_LINE.match(line))]
        if not rows:
            return f"sheet {sheet}"
        low, high = min(rows), max(rows)
        return f"sheet {sheet}, row {low}" if low == high else f"sheet {sheet}, rows {low}-{high}"
    return None


class Unreadable(Exception):
    """The document has no usable text; ``reason`` says why."""

    def __init__(self, reason: ExtractionFailure) -> None:
        super().__init__(reason)
        self.reason: ExtractionFailure = reason


def _chars(entry: Extraction) -> int:
    return len(entry[0]) if isinstance(entry, tuple) else 0


def extract_text(suffix: str, raw: bytes) -> str:
    """The document's text; raises Unreadable with the reason when there is none."""

    if suffix == ".pdf" and PDF_SUPPORTED:
        return _pdf_text(raw)
    if suffix == ".docx":
        return _docx_text(raw)
    if suffix == ".xlsx" and XLSX_SUPPORTED:
        return _xlsx_text(raw)
    if suffix in (".htm", ".html"):
        return _html_text(raw)
    if suffix in (".csv", ".tsv"):
        return _csv_text(raw, tab=suffix == ".tsv")
    raise Unreadable("not_text")


# --- PDF ---------------------------------------------------------------------------


def _pdf_text(raw: bytes) -> str:
    try:
        reader = pypdf.PdfReader(io.BytesIO(raw))
        if reader.is_encrypted and not reader.decrypt(""):
            raise Unreadable("not_text")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise Unreadable("too_large")
        pages: list[str] = []
        total = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            total += len(text)
            if total > MAX_EXTRACTED_CHARS:
                raise Unreadable("too_large")
            pages.append(text)
    except Unreadable:
        raise
    except Exception as exc:  # pypdf raises many types on damaged files
        raise Unreadable("not_text") from exc
    if sum(len(page.strip()) for page in pages) < 20 * max(len(pages), 1):
        raise Unreadable("no_text_layer")
    return clean_pdf_pages(pages)


def clean_pdf_pages(pages: list[str]) -> str:
    page_lines = [
        [line.rstrip() for line in page.replace("�", " ").splitlines()] for page in pages
    ]
    repeated = _repeated_edge_lines(page_lines)
    out: list[str] = []
    for number, lines in enumerate(page_lines, start=1):
        content = [line for line in lines if line.strip()]
        if content and _edge_key(content[0]) in repeated:
            content = content[1:]
        if content and _edge_key(content[-1]) in repeated:
            content = content[:-1]
        out.append(f"[Page {number}]")
        out.extend(_rejoin_hyphenated(content))
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _edge_key(line: str) -> str:
    return " ".join(_DIGITS.sub("#", line).casefold().split())


def _repeated_edge_lines(page_lines: list[list[str]]) -> set[str]:
    """First and last lines that recur on at least three pages: headers and footers."""

    counts: Counter[str] = Counter()
    for lines in page_lines:
        content = [line for line in lines if line.strip()]
        edges = {_edge_key(content[0]), _edge_key(content[-1])} if content else set()
        counts.update(edges)
    return {key for key, count in counts.items() if count >= 3 and key}


def _rejoin_hyphenated(lines: list[str]) -> list[str]:
    joined: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if joined and _HYPHEN_BREAK.search(joined[-1]) and stripped[:1].islower():
            joined[-1] = joined[-1][:-1] + stripped
        else:
            joined.append(line)
    return joined


# --- Word (.docx) ------------------------------------------------------------------


def _docx_text(raw: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_DOCX_XML_BYTES:
                raise Unreadable("too_large")
            xml = archive.read(info)
        root = ElementTree.fromstring(xml)
    except (KeyError, zipfile.BadZipFile, ElementTree.ParseError, ValueError, OSError) as exc:
        raise Unreadable("not_text") from exc
    body = root.find(f"{_W}body")
    if body is None:
        raise Unreadable("not_text")
    lines: list[str] = []
    for block in body:
        if block.tag == f"{_W}p":
            lines.append(_docx_paragraph(block))
        elif block.tag == f"{_W}tbl":
            # One line per table row, cells separated, so a row's values stay together.
            for row in block.iter(f"{_W}tr"):
                cells = [
                    " ".join(_docx_paragraph(p) for p in cell.iter(f"{_W}p")).strip()
                    for cell in row.iter(f"{_W}tc")
                ]
                lines.append(" | ".join(cells))
            lines.append("")
    text = "\n".join(lines).strip()
    if len(text) > MAX_EXTRACTED_CHARS:
        raise Unreadable("too_large")
    if not text:
        raise Unreadable("not_text")
    return text + "\n"


def _docx_paragraph(paragraph: ElementTree.Element) -> str:
    parts: list[str] = []
    for node in paragraph.iter():
        if node.tag == f"{_W}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{_W}tab":
            parts.append("\t")
        elif node.tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
    text = "".join(parts)
    style = paragraph.find(f"{_W}pPr/{_W}pStyle")
    value = style.get(f"{_W}val", "") if style is not None else ""
    level = value[7:] if value.casefold().startswith("heading") else ""
    if text.strip() and (level.isdigit() or value.casefold() == "title"):
        depth = int(level) if level.isdigit() else 1
        return "#" * min(max(depth, 1), 6) + " " + text.strip()
    return text


# --- Excel (.xlsx) -----------------------------------------------------------------


def _xlsx_text(raw: bytes) -> str:
    try:
        workbook = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    except Exception as exc:  # damaged or not really a workbook
        raise Unreadable("not_text") from exc
    lines: list[str] = []
    scanned = 0
    try:
        for sheet in workbook.worksheets:
            if sheet.sheet_state != "visible":
                continue  # hidden sheets hold dropdown lists and helper data, not content
            rows: list[tuple[int, list[tuple[int, str]]]] = []
            for number, values in enumerate(sheet.iter_rows(values_only=True), start=1):
                scanned += len(values)
                if scanned > MAX_SHEET_CELLS:
                    raise Unreadable("too_large")
                cells = [(column, _cell(value)) for column, value in enumerate(values) if _cell(value)]
                if cells:
                    rows.append((number, cells))
            if rows:
                lines.append(f"## Sheet: {sheet.title}")
                lines.extend(_sheet_lines(rows))
                lines.append("")
    finally:
        workbook.close()
    text = "\n".join(lines).strip()
    if len(text) > MAX_EXTRACTED_CHARS:
        raise Unreadable("too_large")
    if not text:
        raise Unreadable("not_text")
    return text + "\n"


def _cell(value: object) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    if isinstance(value, _dt.datetime):
        return value.date().isoformat() if value.time() == _dt.time() else value.isoformat(sep=" ")
    if isinstance(value, (_dt.date, _dt.time)):
        return value.isoformat()
    return " / ".join(part.strip() for part in str(value).splitlines() if part.strip())


def _is_number(text: str) -> bool:
    return bool(re.fullmatch(r"[-+$£€]?\d[\d,]*(\.\d+)?%?", text))


def _sheet_lines(rows: list[tuple[int, list[tuple[int, str]]]]) -> list[str]:
    """Text above the table as plain lines, then one labelled line per table row.

    The header is the first row with at least three cells, none of them numbers, that is
    followed by another non-empty row; a title, a "Prepared by" line or a merged group
    label above it has fewer cells.
    """

    header_index = next(
        (
            index
            for index, (_, cells) in enumerate(rows[:-1])
            if len(cells) >= 3 and not any(_is_number(text) for _, text in cells)
        ),
        None,
    )
    if header_index is None:
        return [" | ".join(text for _, text in cells) for _, cells in rows]
    header = dict(rows[header_index][1])
    lines = [" | ".join(text for _, text in cells) for _, cells in rows[:header_index]]
    lines.append("Columns: " + " | ".join(header.values()))
    for number, cells in rows[header_index + 1 :]:
        parts = [f"{header[column]}: {text}" if column in header else text for column, text in cells]
        lines.append(f"Row {number} | " + " | ".join(parts))
    return lines


# --- CSV / TSV ---------------------------------------------------------------------

CSV_SHEET = "CSV"


def _csv_text(raw: bytes, *, tab: bool = False) -> str:
    """A delimited text file as labelled rows, like a one-sheet workbook.

    The first non-empty row names the columns when none of its cells is a number;
    otherwise the same header search as for workbooks is used. The delimiter is detected
    (comma, semicolon, tab or bar), and text that is not UTF-8 is read as Windows-1252.
    """

    if b"\x00" in raw[:8192]:
        raise Unreadable("not_text")  # a binary file with a .csv name
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    if len(text) > MAX_EXTRACTED_CHARS:
        raise Unreadable("too_large")
    delimiter = "\t" if tab else _delimiter(text[:8192])
    rows: list[tuple[int, list[tuple[int, str]]]] = []
    scanned = 0
    try:
        for number, values in enumerate(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter), start=1):
            scanned += len(values)
            if scanned > MAX_SHEET_CELLS:
                raise Unreadable("too_large")
            cells = [(column, _cell(value.strip())) for column, value in enumerate(values) if _cell(value.strip())]
            if cells:
                rows.append((number, cells))
    except csv.Error as exc:
        raise Unreadable("not_text") from exc
    if not rows:
        raise Unreadable("not_text")
    first = rows[0][1]
    if len(rows) > 1 and not any(_is_number(value) for _, value in first):
        header = dict(first)
        lines = ["Columns: " + " | ".join(header.values())]
        for number, cells in rows[1:]:
            parts = [f"{header[column]}: {value}" if column in header else value for column, value in cells]
            lines.append(f"Row {number} | " + " | ".join(parts))
    else:
        lines = _sheet_lines(rows)
    return "\n".join([f"## Sheet: {CSV_SHEET}", *lines]) + "\n"


def _delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


# --- HTML --------------------------------------------------------------------------

_HIDDEN_HTML = frozenset({"script", "style", "noscript", "template", "svg", "head"})
_BLOCK_HTML = frozenset(
    {
        "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "fieldset",
        "figcaption", "figure", "footer", "form", "header", "hr", "li", "main", "nav", "ol", "p",
        "pre", "section", "table", "tbody", "thead", "tfoot", "ul",
    }
)


class _VisibleText(html.parser.HTMLParser):
    """Collects the text a reader sees, line by line."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._current: list[str] = []
        self._hidden = 0
        self._title: list[str] | None = None
        self._cells_in_row = 0

    def _break(self) -> None:
        line = " ".join("".join(self._current).split())
        if line:
            self.lines.append(line)
        self._current = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._title = []
        elif tag in _HIDDEN_HTML:
            self._hidden += 1
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._break()
            self._current.append("#" * int(tag[1]) + " ")
        elif tag == "tr":
            self._break()
            self._cells_in_row = 0
        elif tag in {"td", "th"}:
            if self._cells_in_row:
                self._current.append(" | ")
            self._cells_in_row += 1
        elif tag in _BLOCK_HTML:
            self._break()

    def handle_endtag(self, tag: str) -> None:
        if tag == "title" and self._title is not None:
            title = " ".join("".join(self._title).split())
            if title:
                self.lines.insert(0, f"# {title}")
            self._title = None
        elif tag in _HIDDEN_HTML:
            self._hidden = max(self._hidden - 1, 0)
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6", "tr"} or tag in _BLOCK_HTML:
            self._break()

    def handle_data(self, data: str) -> None:
        if self._title is not None:
            self._title.append(data)
        elif not self._hidden:
            self._current.append(data)

    def close(self) -> None:
        super().close()
        self._break()


def _html_text(raw: bytes) -> str:
    try:
        source = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        source = raw.decode("cp1252", errors="replace")
    parser = _VisibleText()
    try:
        parser.feed(source)
        parser.close()
    except Exception as exc:  # html.parser is lenient; this is only a safety net
        raise Unreadable("not_text") from exc
    # A page title repeated as the first heading is kept once.
    lines = [line for index, line in enumerate(parser.lines) if index == 0 or line != parser.lines[index - 1]]
    text = "\n".join(lines).strip()
    if len(text) > MAX_EXTRACTED_CHARS:
        raise Unreadable("too_large")
    if not text:
        raise Unreadable("not_text")
    return text + "\n"
