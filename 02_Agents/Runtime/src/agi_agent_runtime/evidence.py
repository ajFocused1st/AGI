"""Host-owned construction of bounded evidence bundles from approved tool results."""

from __future__ import annotations

import re

import hashlib
import json
import uuid

from agi_contracts import EvidenceBundle, EvidenceItem, ToolRequest, ToolResult


def build_evidence_bundle(
    requests: list[ToolRequest], results: list[ToolResult]
) -> EvidenceBundle:
    request_by_id = {request.request_id: request for request in requests}
    items: list[EvidenceItem] = []
    # Two searches often return the same passage; the model should read it once.
    seen_passages: set[tuple[str, int, int, str]] = set()
    for result in results:
        if not result.success:
            continue
        if result.tool_name == "calculator":
            item = _calculator_evidence_item(result)
            if item is not None:
                items.append(item)
            continue
        if result.tool_name == "table_calculate":
            item = _table_calculation_item(result)
            if item is not None:
                items.append(item)
            continue
        if result.tool_name == "read_only_file_reader":
            items.extend(_reader_evidence_items(result))
            continue
        if result.tool_name == WEB_SEARCH_TOOL:
            items.extend(_web_evidence_items(result))
            continue
        if result.tool_name == MEMORY_TOOL:
            items.extend(_memory_evidence_items(result))
            continue
        if result.tool_name != "read_only_file_search":
            continue
        request = request_by_id.get(result.request_id)
        query = request.arguments.get("query") if request else None
        if not isinstance(query, str) or not query.strip():
            continue
        matches = result.output.get("matches")
        if not isinstance(matches, list):
            continue
        for match in matches:
            if not isinstance(match, dict):
                continue
            source_hash = match.get("content_sha256")
            if not isinstance(source_hash, str) or len(source_hash) != 64:
                continue
            excerpt = _sanitize_excerpt(str(match.get("snippet", "")))
            if not excerpt:
                continue
            line_start = int(match.get("line_start", 1))
            line_end = int(match.get("line_end", 1))
            passage = (str(match["source_id"]), line_start, line_end, excerpt)
            if passage in seen_passages:
                continue
            seen_passages.add(passage)
            title = match.get("document_title")
            location = match.get("location")
            items.append(
                EvidenceItem(
                    source_id=safe_source_id(str(match["source_id"])),
                    source_hash=source_hash,
                    excerpt=excerpt,
                    retrieval_query=query,
                    retrieval_tool=result.tool_name,
                    metadata={
                        "relative_path": str(match.get("relative_path", "")),
                        "line_start": line_start,
                        "line_end": line_end,
                        **(
                            {"document_title": _sanitize_excerpt(title)[:200]}
                            if isinstance(title, str) and title.strip()
                            else {}
                        ),
                        **(
                            {"location": _sanitize_excerpt(location)[:120]}
                            if isinstance(location, str) and location.strip()
                            else {}
                        ),
                    },
                )
            )
    items = _with_stable_ids(items)
    digest_payload = [
        {
            "source_id": item.source_id,
            "source_hash": item.source_hash,
            "excerpt": item.excerpt,
            "retrieval_query": item.retrieval_query,
            "retrieval_tool": item.retrieval_tool,
            "metadata": item.metadata,
        }
        for item in items
    ]
    encoded = json.dumps(
        digest_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return EvidenceBundle(
        items=items,
        source_count=len({item.source_id for item in items}),
        evidence_count=len(items),
        bundle_hash=hashlib.sha256(encoded).hexdigest(),
    )


_EVIDENCE_NAMESPACE = uuid.UUID("6f2c1e9a-4b7d-5a3e-9c1f-2d8e7b4a6c05")


def _with_stable_ids(items: list[EvidenceItem]) -> list[EvidenceItem]:
    """Give each item an id derived from its content, and drop exact repeats.

    The bundle is rebuilt after every dispatch. With random ids, a search made after
    the answer was written (a follow-up or bridge search) gave every item a new id and
    left the answer's citations pointing at nothing. The same passage now keeps the
    same id for the whole run.
    """

    stable: list[EvidenceItem] = []
    seen: set[uuid.UUID] = set()
    for item in items:
        key = json.dumps(
            [item.source_id, item.source_hash, item.excerpt, item.metadata.get("line_start"), item.metadata.get("line_end")],
            ensure_ascii=False,
            default=str,
        )
        evidence_id = uuid.uuid5(_EVIDENCE_NAMESPACE, key)
        if evidence_id in seen:
            continue  # the same passage or calculation twice: read it once
        seen.add(evidence_id)
        stable.append(item.model_copy(update={"evidence_id": evidence_id}))
    return stable


_UNSAFE_ID_CHARACTERS = re.compile(r"[^A-Za-z0-9_.:-]")
_MAX_SOURCE_ID = 128


def safe_source_id(source_id: str) -> str:
    """A source id the evidence contract accepts, for any file name.

    Ids allow only letters, digits and "_.:-" (128 at most), but documents may be named
    "MINIMUM QUALIFICATIONS (Q-04DY).xlsx" or sit in "reports/q3.txt". Other characters
    become "_"; a changed id ends in a short hash of the original so two names that
    differ only in those characters stay apart. The real path is kept in the metadata.
    """

    safe = _UNSAFE_ID_CHARACTERS.sub("_", source_id.strip())
    if not safe[:1].isalpha():
        safe = "s" + safe
    if safe == source_id and len(safe) <= _MAX_SOURCE_ID:
        return safe
    digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:10]
    return f"{safe[: _MAX_SOURCE_ID - 11]}-{digest}"


def _sanitize_excerpt(value: str) -> str:
    return " ".join(value.replace("\x00", "").split())[:4096]


_MAX_READER_LINES = 64


_PAGE_LINE = re.compile(r"^\[Page (\d+)\]$")
_SHEET_LINE = re.compile(r"^## Sheet: (.+)$")
_ROW_LINE = re.compile(r"^Row (\d+) \| ")


class _LocationTracker:
    """The page or sheet row of each line a reader returned, from the markers it passes.

    Starts from the reader's location for its first line ("page 355", "sheet Items, ...")
    and follows "[Page N]", "## Sheet: X" and "Row N |" lines from there.
    """

    def __init__(self, start: object) -> None:
        self.page: int | None = None
        self.sheet: str | None = None
        if isinstance(start, str):
            page = re.match(r"pages? (\d+)", start)
            sheet = re.match(r"sheet ([^,]+)", start)
            self.page = int(page.group(1)) if page else None
            self.sheet = sheet.group(1).strip() if sheet else None

    def update(self, line: str) -> str | None:
        text = line.strip()
        if marker := _PAGE_LINE.match(text):
            self.page = int(marker.group(1))
        elif marker := _SHEET_LINE.match(text):
            self.sheet = marker.group(1).strip()
        if self.page is not None:
            return f"page {self.page}"
        if self.sheet is not None:
            row = _ROW_LINE.match(text)
            return f"sheet {self.sheet}, row {row.group(1)}" if row else f"sheet {self.sheet}"
        return None


def _reader_evidence_items(result: ToolResult) -> list[EvidenceItem]:
    """One citable item per non-empty line, so citations stay line-precise."""

    output = result.output
    source_hash = output.get("content_sha256")
    content = output.get("content")
    if not isinstance(source_hash, str) or len(source_hash) != 64 or not isinstance(content, str):
        return []
    try:
        first_line = int(output.get("line_start", 1))
    except (TypeError, ValueError):
        return []
    source_id = str(output.get("source_id", ""))
    relative_path = str(output.get("relative_path", ""))
    query = f"{relative_path}:{first_line}"
    items: list[EvidenceItem] = []
    title: str | None = None
    tracker = _LocationTracker(output.get("start_location"))
    for offset, line in enumerate(content.splitlines()):
        location = tracker.update(line)
        excerpt = _sanitize_excerpt(line)
        if not excerpt:
            continue
        if excerpt.startswith("#"):
            title = excerpt.lstrip("#").strip()[:200] or None
        line_number = first_line + offset
        items.append(
            EvidenceItem(
                source_id=safe_source_id(source_id),
                source_hash=source_hash,
                excerpt=excerpt,
                retrieval_query=query,
                retrieval_tool=result.tool_name,
                metadata={
                    "relative_path": relative_path,
                    "line_start": line_number,
                    "line_end": line_number,
                    **({"document_title": title} if title else {}),
                    **({"location": location} if location else {}),
                },
            )
        )
        if len(items) >= _MAX_READER_LINES:
            break
    return items


WEB_SEARCH_TOOL = "web_search"


def _web_evidence_items(result: ToolResult) -> list[EvidenceItem]:
    """One citable item per web result: its snippet, page title and address.

    Web text is checked like a document passage (source_type "web"), but it is never
    readable with the file reader, and its address is kept as the source path.
    """

    query = result.output.get("query")
    results = result.output.get("results")
    if not isinstance(query, str) or not query.strip() or not isinstance(results, list):
        return []
    items: list[EvidenceItem] = []
    for entry in results:
        if not isinstance(entry, dict):
            continue
        source_hash = entry.get("content_sha256")
        url = entry.get("url")
        domain = entry.get("domain")
        excerpt = _sanitize_excerpt(str(entry.get("snippet", "")))
        if (
            not isinstance(source_hash, str)
            or len(source_hash) != 64
            or not isinstance(url, str)
            or not isinstance(domain, str)
            or not domain
            or not excerpt
        ):
            continue
        title = entry.get("title")
        age = entry.get("age")
        items.append(
            EvidenceItem(
                source_id=safe_source_id(f"web:{domain}"),
                source_hash=source_hash,
                source_type="web",
                excerpt=excerpt,
                retrieval_query=query[:200],
                retrieval_tool=result.tool_name,
                metadata={
                    "relative_path": url[:2000],
                    "url": url[:2000],
                    "location": _sanitize_excerpt(domain)[:120],
                    **(
                        {"document_title": _sanitize_excerpt(title)[:200]}
                        if isinstance(title, str) and title.strip()
                        else {}
                    ),
                    **({"page_age": _sanitize_excerpt(age)[:40]} if isinstance(age, str) and age.strip() else {}),
                },
            )
        )
    return items


MEMORY_TOOL = "memory_recall"


def _memory_evidence_items(result: ToolResult) -> list[EvidenceItem]:
    """Remembered passages, already re-checked by the tool, as ordinary evidence.

    They keep their original source (the same document id and path, or the same web
    address), so the grader checks them exactly like a fresh search result and the file
    reader can open the document they came from.
    """

    query = result.output.get("query")
    passages = result.output.get("passages")
    if not isinstance(query, str) or not query.strip() or not isinstance(passages, list):
        return []
    items: list[EvidenceItem] = []
    for entry in passages:
        if not isinstance(entry, dict):
            continue
        source_type = entry.get("source_type")
        source_hash = entry.get("content_sha256")
        source_id = entry.get("source_id")
        excerpt = _sanitize_excerpt(str(entry.get("excerpt", "")))
        raw_metadata = entry.get("metadata")
        if (
            source_type not in {"document", "web", "taught"}
            or not isinstance(source_hash, str)
            or len(source_hash) != 64
            or not isinstance(source_id, str)
            or not source_id
            or not excerpt
            or not isinstance(raw_metadata, dict)
        ):
            continue
        metadata = {
            key: value
            for key, value in raw_metadata.items()
            if key
            in {"relative_path", "url", "location", "document_title", "page_age", "line_start", "line_end", "fact_id"}
            and isinstance(value, (str, int))
        }
        metadata["relative_path"] = str(metadata.get("relative_path") or entry.get("source_path") or source_id)[:2000]
        metadata["remembered_at"] = str(entry.get("remembered_at", ""))[:40]
        metadata["first_retrieved_at"] = str(raw_metadata.get("first_retrieved_at") or entry.get("remembered_at", ""))[:40]
        metadata["past_question"] = _sanitize_excerpt(str(entry.get("past_question", "")))[:300]
        items.append(
            EvidenceItem(
                source_id=safe_source_id(source_id),
                source_hash=source_hash,
                source_type=source_type,
                excerpt=excerpt,
                retrieval_query=query[:200],
                retrieval_tool=result.tool_name,
                metadata=metadata,
            )
        )
    return items


def _table_calculation_item(result: ToolResult) -> EvidenceItem | None:
    """The host's exact result over spreadsheet rows, with the file and rows it used."""

    summary = result.output.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return None
    value = result.output.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        value = None
    relative_path = str(result.output.get("relative_path", ""))
    excerpt = _sanitize_excerpt(f"From {relative_path}: {summary}" if relative_path else summary)
    payload = {
        "tool": result.tool_name,
        "content_sha256": result.output.get("content_sha256"),
        "summary": summary,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    location = result.output.get("location")
    return EvidenceItem(
        source_id=f"tool:{result.tool_name}",
        source_hash=hashlib.sha256(encoded).hexdigest(),
        source_type="tool_result",
        excerpt=excerpt,
        retrieval_query=summary[:200],
        retrieval_tool=result.tool_name,
        metadata={
            "value": value,
            "relative_path": relative_path,
            **(
                {"location": _sanitize_excerpt(location)[:120]}
                if isinstance(location, str) and location.strip()
                else {}
            ),
        },
    )


def _calculator_evidence_item(result: ToolResult) -> EvidenceItem | None:
    expression = result.output.get("expression")
    value = result.output.get("value")
    if not isinstance(expression, str) or not expression.strip():
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    payload = {
        "tool": result.tool_name,
        "expression": expression,
        "value": value,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    source_hash = hashlib.sha256(encoded).hexdigest()
    return EvidenceItem(
        source_id=f"tool:{result.tool_name}",
        source_hash=source_hash,
        source_type="tool_result",
        excerpt=f"{expression} = {value}",
        retrieval_query=expression,
        retrieval_tool=result.tool_name,
        metadata={
            "expression": expression,
            "value": value,
        },
    )
