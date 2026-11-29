"""Plain text from PDF and Word documents, so the search and reader can use them.

Extraction is slow for a large PDF (a 700-page textbook takes ~25 s), so results are kept
in memory for the process and, when a cache folder is configured, on disk keyed by the
file's SHA-256. Searches then read cached text and stay inside their time limit.

PDF text is cleaned conservatively: words hyphenated across a line break are rejoined,
lines repeated at the top or bottom of many pages (running headers, page footers) are
dropped, and each page starts with a ``[Page N]`` line (N is the PDF viewer's page
number) so answers can cite a page. A PDF with no text layer (a scan) is reported, never
guessed at: reading it needs OCR.
"""

from __future__ import annotations

import hashlib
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

PDF_SUPPORTED = pypdf is not None
EXTRACTED_EXTENSIONS = frozenset({".docx", *({".pdf"} if PDF_SUPPORTED else set())})

# Bounds on what one document may expand to.
MAX_DOCUMENT_BYTES = 104_857_600  # 100 MB on disk
MAX_EXTRACTED_CHARS = 8_000_000
MAX_PDF_PAGES = 3_000
MAX_DOCX_XML_BYTES = 52_428_800  # uncompressed word/document.xml
_CACHE_VERSION = 1
_MEMORY_SLOTS = 16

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
            self._memory[(str(path), size, mtime_ns)] = result
            while len(self._memory) > _MEMORY_SLOTS:
                self._memory.popitem(last=False)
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


class Unreadable(Exception):
    """The document has no usable text; ``reason`` says why."""

    def __init__(self, reason: ExtractionFailure) -> None:
        super().__init__(reason)
        self.reason: ExtractionFailure = reason


def extract_text(suffix: str, raw: bytes) -> str:
    """The document's text; raises Unreadable with the reason when there is none."""

    if suffix == ".pdf" and PDF_SUPPORTED:
        return _pdf_text(raw)
    if suffix == ".docx":
        return _docx_text(raw)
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
