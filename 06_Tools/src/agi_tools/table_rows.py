"""Every table row a question pins down, not just the best-ranked passages.

Spreadsheets are extracted as one line per row ("Row 7 | Site: Eastgate Annex | ..."). A
question that names cell values ("How many Brakes items are at Eastgate Annex?") needs
*all* the rows holding them, which passage ranking cannot promise: it returns the top
few passages. This module finds the cell values a query names and returns every row of
that sheet that holds them, with the count stated.

Matching is by the table's own values only, so it works on any spreadsheet:

- a value counts when the query contains it as whole words (a trailing plural "s" is
  allowed: "levers" names "lever"); numbers, and values under four characters, are
  ignored because they match too much by accident;
- values in the same column are alternatives (OR); different columns must all hold
  (AND);
- when the query pins down at most three rows, rows in *other* sheets that share one of
  their values are added (an item's supplier name leads to that supplier's row), so
  "who do I call about item X" can be answered.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_SHEET = re.compile(r"^## Sheet: (.+)$")
_ROW = re.compile(r"^Row (\d+) \| (.*)$")
_NUMERIC = re.compile(r"[-+$£€]?\d[\d,]*(\.\d+)?%?( units?)?", re.IGNORECASE)
MIN_VALUE_CHARS = 4
MAX_ROWS_SHOWN = 15
MAX_SNIPPET_CHARS = 3_500
MAX_JOIN_SOURCE_ROWS = 3
# More rows than a lookup returns are worth their space only when the query counts or
# lists ("How many Brakes items ...", "Which items ..."); a memo question that merely
# names a site should not be flooded with every row stocked there.
MAX_LOOKUP_ROWS = 3
_COUNTS_OR_LISTS = re.compile(
    r"\b(how many|which|list|number of|count|name (all|every|each))\b", re.IGNORECASE
)
# Dates are shared by unrelated rows ("counted on 2026-03-03"); they never link two rows.
_DATE_LIKE = re.compile(
    r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}|\d{1,2} [A-Za-z]+ \d{4}|[A-Za-z]+ \d{1,2},? \d{4}"
)


@dataclass(frozen=True, slots=True)
class TableRow:
    line_number: int  # 1-based line in the extracted text
    row_number: int  # spreadsheet row
    cells: dict[str, str]
    text: str


@dataclass(slots=True)
class Table:
    sheet: str
    rows: list[TableRow] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class RowMatch:
    """Rows to return as one search match, with the sentence that says what they are."""

    line_start: int
    line_end: int
    text: str


def tables_in(lines: list[str]) -> list[Table]:
    """The labelled row lines of an extracted spreadsheet, grouped by sheet."""

    tables: list[Table] = []
    current: Table | None = None
    for number, line in enumerate(lines, start=1):
        sheet = _SHEET.match(line)
        if sheet:
            current = Table(sheet=sheet.group(1).strip())
            tables.append(current)
            continue
        row = _ROW.match(line)
        if row is None or current is None:
            continue
        cells: dict[str, str] = {}
        for part in row.group(2).split(" | "):
            column, separator, value = part.partition(": ")
            if separator and column.strip() and value.strip():
                cells[column.strip()] = value.strip()
        if cells:
            current.rows.append(TableRow(number, int(row.group(1)), cells, line))
    return [table for table in tables if table.rows]


def _searchable(value: str) -> bool:
    return len(value) >= MIN_VALUE_CHARS and not _NUMERIC.fullmatch(value)


def _named_in(query: str, value: str) -> bool:
    pattern = r"(?<!\w)" + re.escape(value.casefold()) + r"(?:e?s)?(?!\w)"
    return re.search(pattern, query) is not None


def _filters(table: Table, query: str) -> dict[str, set[str]]:
    """Column -> the values of that column the query names."""

    named: dict[str, set[str]] = {}
    for row in table.rows:
        for column, value in row.cells.items():
            if _searchable(value) and _named_in(query, value):
                named.setdefault(column, set()).add(value)
    # A value also inside a longer named value of the same column ("Brake" within
    # "Brake pads") is part of that longer name, not a filter of its own.
    for column, values in named.items():
        named[column] = {
            value
            for value in values
            if not any(value != other and value.casefold() in other.casefold() for other in values)
        }
    # In the sheet's column order, so the description reads the same on every run.
    order = list(dict.fromkeys(column for row in table.rows for column in row.cells))
    return {column: named[column] for column in order if column in named}


def _describe(filters: dict[str, set[str]]) -> str:
    return " and ".join(
        f"{column} is {' or '.join(sorted(values))}" for column, values in filters.items()
    )


def _match(sheet: str, heading: str, rows: list[TableRow]) -> RowMatch:
    shown = rows[:MAX_ROWS_SHOWN]
    note = "" if len(shown) == len(rows) else f" (first {len(shown)} shown)"
    lines = [f"{heading}{note}:"]
    used = len(lines[0])
    for row in shown:
        if used + len(row.text) > MAX_SNIPPET_CHARS:
            lines.append(f"... {len(rows) - (len(lines) - 1)} more rows not shown")
            break
        lines.append(row.text)
        used += len(row.text) + 1
    return RowMatch(
        line_start=min(row.line_number for row in shown),
        line_end=max(row.line_number for row in shown),
        text="\n".join(lines),
    )


def row_matches(lines: list[str], query: str) -> list[RowMatch]:
    """Every row of each sheet holding the values the query names, then related rows."""

    folded = " ".join(query.casefold().split())
    counts_or_lists = bool(_COUNTS_OR_LISTS.search(query))
    tables = tables_in(lines)
    found: list[RowMatch] = []
    pinned: list[tuple[Table, list[TableRow]]] = []
    for table in tables:
        filters = _filters(table, folded)
        if not filters:
            continue
        rows = [
            row
            for row in table.rows
            if all(row.cells.get(column) in values for column, values in filters.items())
        ]
        if not rows or (len(rows) > MAX_LOOKUP_ROWS and not counts_or_lists):
            continue
        count = f"{len(rows)} row{'s' if len(rows) != 1 else ''}"
        found.append(_match(table.sheet, f"{count} in sheet {table.sheet} where {_describe(filters)}", rows))
        pinned.append((table, rows))
    found.extend(_related(tables, pinned, MAX_ROWS_SHOWN if counts_or_lists else MAX_LOOKUP_ROWS))
    return found


def _related(
    tables: list[Table], pinned: Iterable[tuple[Table, list[TableRow]]], max_linked: int
) -> list[RowMatch]:
    """Rows in other sheets that share a value with a few pinned-down rows."""

    related: list[RowMatch] = []
    pinned = list(pinned)
    pinned_sheets = {table.sheet for table, _ in pinned}
    for table, rows in pinned:
        if len(rows) > MAX_JOIN_SOURCE_ROWS:
            continue
        values = {
            value
            for row in rows
            for value in row.cells.values()
            if _searchable(value) and not _DATE_LIKE.fullmatch(value)
        }
        for other in tables:
            if other.sheet == table.sheet or other.sheet in pinned_sheets:
                continue
            linked = [row for row in other.rows if values & set(row.cells.values())]
            if not linked or len(linked) > max_linked:
                continue
            shared = sorted(values & {value for row in linked for value in row.cells.values()})
            heading = (
                f"Related: {len(linked)} row{'s' if len(linked) != 1 else ''} in sheet "
                f"{other.sheet} sharing {', '.join(shared)}"
            )
            related.append(_match(other.sheet, heading, linked))
    return related
