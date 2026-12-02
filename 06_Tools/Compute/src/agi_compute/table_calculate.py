"""Exact sums, counts, averages and extremes over spreadsheet rows, computed by the host.

A small model that is shown the right rows still miscounts them or adds them up wrong.
This tool takes the model's choice of *what* to compute (a column, an operation, and the
cell values that pick the rows) and does the filtering and arithmetic itself, over every
row of the sheet rather than only the rows a search happened to show.

The model chooses names it can read in the evidence: the file from ``readable_documents``
and column names from the sheet's ``Columns:`` line. Names are matched without regard to
case or spacing, and an unknown sheet, column or value is reported with the names that do
exist, so a wrong guess can be corrected rather than silently computing over nothing.
"""

from __future__ import annotations

import asyncio
import re
from enum import Enum
from typing import Literal

from agi_contracts import RiskLevel
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agi_tool_core.base import BaseTool, ToolInputError
from agi_filesystem.document_text import locate
from agi_filesystem.file_reader import ReadOnlyFileReader, ReadOnlyFileReaderInput, safe_relative_path
from agi_filesystem.table_rows import Table, TableRow, tables_in

MAX_FILTER_COLUMNS = 4
MAX_FILTER_VALUES = 12
MAX_ROWS_LISTED = 25
# A row that totals other rows ("Subtotal - Brakes", "Grand total") would count them twice.
_TOTAL_ROW = re.compile(r"^\W*(sub-?\s?total|grand\s+total|totals?)\b", re.IGNORECASE)
_NUMBER = re.compile(r"^[-+]?[$£€]?\s*[-+]?\d[\d,]*(\.\d+)?\s*%?(\s*[A-Za-z]{1,12})?$")


class TableOperation(str, Enum):
    SUM = "sum"
    COUNT = "count"
    AVERAGE = "average"
    MIN = "min"
    MAX = "max"


class TableCalculateInput(BaseModel):
    """Which file, sheet, column and rows; the host does the arithmetic."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    root_label: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    relative_path: str = Field(min_length=1, max_length=512)
    # A plain list of names (not an Enum, whose schema is a reference) so the model sees them.
    operation: Literal["sum", "count", "average", "min", "max"] = Field(
        description="sum, count, average, min or max over the selected rows"
    )
    column: str | None = Field(
        default=None,
        max_length=120,
        description=(
            "Numeric column to compute over, as named on the sheet's Columns line, or two "
            'columns multiplied row by row ("Unit Price * Quantity"); not needed for count'
        ),
    )
    sheet: str | None = Field(
        default=None, max_length=120, description="Sheet name; optional when only one sheet has the column"
    )
    where: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            "Rows to include: column name -> accepted cell values (any of them), e.g. "
            '{"Region": ["North", "South"], "Status": ["Open"]}. Several columns must all '
            "match. Empty means every row."
        ),
    )

    @field_validator("relative_path")
    @classmethod
    def relative_path_must_be_safe(cls, value: str) -> str:
        return safe_relative_path(value)

    @field_validator("where")
    @classmethod
    def bounded_filters(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        if len(value) > MAX_FILTER_COLUMNS:
            raise ValueError(f"at most {MAX_FILTER_COLUMNS} filter columns")
        for column, accepted in value.items():
            if not column.strip() or not accepted:
                raise ValueError("each filter needs a column name and at least one value")
            if len(accepted) > MAX_FILTER_VALUES:
                raise ValueError(f"at most {MAX_FILTER_VALUES} values per filter column")
        return value


class TableCalculateOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    root_label: str
    relative_path: str
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sheet: str
    operation: str
    column: str | None
    where: dict[str, list[str]]
    value: int | float | None
    rows_matched: int = Field(ge=0)
    total_rows_left_out: list[int]
    rows_without_number: list[int]
    row_numbers: list[int]
    # For min/max: the rows holding the extreme value.
    extreme_rows: list[str]
    rows: list[str]
    location: str | None
    summary: str


def _key(name: str) -> str:
    return " ".join(name.casefold().split())


def _value_key(value: str) -> str:
    folded = _key(value)
    return folded[:-1] if folded.endswith("s") and len(folded) > 4 else folded


def _number(cell: str) -> float | None:
    text = cell.strip()
    if not _NUMBER.match(text):
        return None
    digits = re.sub(r"[^\d.\-+]", "", text.replace(",", ""))
    try:
        return float(digits)
    except ValueError:
        return None


def _tidy(value: float) -> int | float:
    rounded = round(value, 6)
    return int(rounded) if rounded == int(rounded) else rounded


# "Unit Price * Qty on Hand": the two columns are multiplied in each row first.
_TIMES = re.compile(r"\s+[*x×]\s+|\s*[*×]\s*")


def _factors(column: str | None) -> list[str]:
    return [part.strip() for part in _TIMES.split(column) if part.strip()] if column else []


def _columns_by_sheet(tables: list[Table]) -> str:
    listing = "; ".join(
        f"{table.sheet}: {', '.join(dict.fromkeys(c for row in table.rows for c in row.cells))}"
        for table in tables
    )
    return f"Columns by sheet are: {listing}"


def _resolve_column(name: str, columns: list[str], what: str) -> str:
    by_key = {_key(column): column for column in columns}
    found = by_key.get(_key(name))
    if found is None:
        raise ToolInputError(f"{what} {name!r} is not a column; columns are: {', '.join(columns)}")
    return found


# Files whose text is table rows ("## Sheet" / "Row N | ..."), see document_text.
TABLE_SUFFIXES = frozenset({".xlsx", ".csv", ".tsv"})


class TableCalculate(BaseTool[TableCalculateInput, TableCalculateOutput]):
    """Filter a spreadsheet's rows and compute over a column, exactly."""

    name = "table_calculate"
    description = (
        "Compute an exact sum, count, average, min or max over spreadsheet rows. Use it for "
        "totals, counts and averages of table rows instead of adding them up yourself."
    )
    risk_level = RiskLevel.LOW
    permissions_required = ("filesystem.read.readonly",)
    human_approval_required = False
    timeout_seconds = 5.0
    input_model = TableCalculateInput
    output_model = TableCalculateOutput

    def __init__(self, reader: ReadOnlyFileReader) -> None:
        # The reader's root handling, safety checks and extraction cache, unchanged.
        self._reader = reader

    def preflight(self, tool_input: TableCalculateInput) -> list[str]:
        # Prose has no table rows: refuse before dispatch rather than fail as a tool call.
        suffix = "." + tool_input.relative_path.rsplit(".", 1)[-1].casefold() if "." in tool_input.relative_path else ""
        if suffix not in TABLE_SUFFIXES:
            return [
                "relative_path: table_calculate works only on spreadsheets "
                f"({', '.join(sorted(TABLE_SUFFIXES))}); use the search or reader for text"
            ]
        return self._reader.preflight(
            ReadOnlyFileReaderInput(root_label=tool_input.root_label, relative_path=tool_input.relative_path)
        )

    async def run(self, tool_input: TableCalculateInput) -> TableCalculateOutput:
        return await asyncio.to_thread(self._run_sync, tool_input)

    def _run_sync(self, tool_input: TableCalculateInput) -> TableCalculateOutput:
        label, relative_path, content, content_sha256 = self._reader.full_text(
            tool_input.root_label, tool_input.relative_path
        )
        return self._calculate(
            tool_input, f"{label}:{relative_path}", label, relative_path, content_sha256, content.splitlines()
        )

    def _calculate(
        self,
        tool_input: TableCalculateInput,
        source_id: str,
        root_label: str,
        relative_path: str,
        content_sha256: str,
        lines: list[str],
    ) -> TableCalculateOutput:
        tables = tables_in(lines)
        if not tables:
            raise ToolInputError("the file has no spreadsheet rows to compute over")
        operation = TableOperation(tool_input.operation)
        if not tool_input.column and operation != TableOperation.COUNT:
            raise ToolInputError(f"{operation.value} needs a column. {_columns_by_sheet(tables)}")
        table = self._choose_table(tables, tool_input)
        columns = list(dict.fromkeys(column for row in table.rows for column in row.cells))
        factors = [_resolve_column(name, columns, "column") for name in _factors(tool_input.column)]
        column = " * ".join(factors) if factors else None

        filters: dict[str, set[str]] = {}
        shown_filters: dict[str, list[str]] = {}
        for name, accepted in tool_input.where.items():
            resolved = _resolve_column(name, columns, "filter column")
            keys = {_value_key(value) for value in accepted}
            present = {_value_key(row.cells.get(resolved, "")) for row in table.rows}
            if not keys & present:
                examples = sorted({row.cells[resolved] for row in table.rows if resolved in row.cells})
                raise ToolInputError(
                    f"no row of sheet {table.sheet} has {resolved} = {' or '.join(accepted)}; "
                    f"values in that column include: {', '.join(examples[:15])}"
                )
            filters[resolved] = keys
            shown_filters[resolved] = list(accepted)

        totals = [row for row in table.rows if any(_TOTAL_ROW.match(cell) for cell in row.cells.values())]
        rows = [
            row
            for row in table.rows
            if row not in totals
            and all(_value_key(row.cells.get(name, "")) in keys for name, keys in filters.items())
        ]
        numbers: list[tuple[TableRow, float]] = []
        without: list[int] = []
        if column is not None:
            for row in rows:
                number = 1.0
                for factor in factors:
                    value_in_cell = _number(row.cells.get(factor, ""))
                    number = None if value_in_cell is None or number is None else number * value_in_cell
                if number is None:
                    without.append(row.row_number)
                else:
                    numbers.append((row, number))

        value: int | float | None
        extreme: list[TableRow] = []
        counted = rows
        if operation == TableOperation.COUNT and column is not None:
            # A count is of rows with a value in the column, text or number ("Item Code"),
            # so counting items by their name or code column does not come out as 0.
            counted = [row for row in rows if all(row.cells.get(factor, "").strip() for factor in factors)]
            without = [row.row_number for row in rows if row not in counted]
        if operation == TableOperation.COUNT:
            value = len(counted)
        elif not numbers:
            value = None
        elif operation == TableOperation.SUM:
            value = _tidy(sum(number for _, number in numbers))
        elif operation == TableOperation.AVERAGE:
            value = _tidy(sum(number for _, number in numbers) / len(numbers))
        else:
            pick = max if operation == TableOperation.MAX else min
            best = pick(number for _, number in numbers)
            value = _tidy(best)
            extreme = [row for row, number in numbers if number == best]

        used = (
            counted
            if operation == TableOperation.COUNT
            else [row for row, _ in numbers] if column is not None else rows
        )
        left_out = [row.row_number for row in totals]
        summary = self._summary(table.sheet, operation, column, shown_filters, value, used, without, extreme, left_out)
        location = None
        if rows:
            location = locate(lines, min(row.line_number for row in rows), max(row.line_number for row in rows))
        return TableCalculateOutput(
            source_id=source_id,
            root_label=root_label,
            relative_path=relative_path,
            content_sha256=content_sha256,
            sheet=table.sheet,
            operation=operation.value,
            column=column,
            where=shown_filters,
            value=value,
            rows_matched=len(rows),
            total_rows_left_out=left_out,
            rows_without_number=without,
            row_numbers=[row.row_number for row in used],
            extreme_rows=[row.text for row in extreme],
            rows=[row.text for row in used[:MAX_ROWS_LISTED]],
            location=location,
            summary=summary,
        )

    @staticmethod
    def _choose_table(tables: list[Table], tool_input: TableCalculateInput) -> Table:
        if tool_input.sheet:
            for table in tables:
                if _key(table.sheet) == _key(tool_input.sheet):
                    return table
            raise ToolInputError(
                f"no sheet named {tool_input.sheet!r}; sheets are: {', '.join(t.sheet for t in tables)}"
            )
        wanted = [_key(name) for name in [*_factors(tool_input.column), *tool_input.where] if name]
        candidates = [
            table
            for table in tables
            if all(any(_key(column) == name for row in table.rows for column in row.cells) for name in wanted)
        ]
        if len(candidates) == 1 or (not wanted and len(tables) == 1):
            return candidates[0] if candidates else tables[0]
        if candidates:
            raise ToolInputError(
                f"name the sheet; several sheets have those columns: {', '.join(t.sheet for t in candidates)}"
            )
        raise ToolInputError(f"no sheet has all of those columns. {_columns_by_sheet(tables)}")

    @staticmethod
    def _summary(
        sheet: str,
        operation: TableOperation,
        column: str | None,
        filters: dict[str, list[str]],
        value: int | float | None,
        used: list[TableRow],
        without: list[int],
        extreme: list[TableRow],
        left_out: list[int],
    ) -> str:
        where = " and ".join(f"{name} is {' or '.join(values)}" for name, values in filters.items())
        scope = f"sheet {sheet}" + (f" where {where}" if where else "")
        count = f"{len(used)} row{'s' if len(used) != 1 else ''}"
        listed = ", ".join(str(row.row_number) for row in used[:MAX_ROWS_LISTED])
        more = "" if len(used) <= MAX_ROWS_LISTED else f" and {len(used) - MAX_ROWS_LISTED} more"
        rows = f" (row{'s' if len(used) != 1 else ''} {listed}{more})" if used else ""
        result = "no numeric values" if value is None else f"{value:,}"
        if operation == TableOperation.COUNT:
            text = f"{count} in {scope}" + (f" have a value in {column}" if column else "") + rows
            text = f"Count = {value}: {text}"
        elif operation in (TableOperation.MIN, TableOperation.MAX):
            word = "Highest" if operation == TableOperation.MAX else "Lowest"
            text = f"{word} {column} among {count} in {scope} = {result}"
            if extreme:
                text += "; held by " + "; ".join(row.text for row in extreme[:3])
        else:
            word = "Sum" if operation == TableOperation.SUM else "Average"
            text = f"{word} of {column} over {count} in {scope} = {result}{rows}"
        if without:
            text += f"; {len(without)} matching row(s) had no number in {column}: rows {', '.join(map(str, without[:10]))}"
        if left_out:
            text += f"; total rows left out so nothing is counted twice: rows {', '.join(map(str, left_out[:10]))}"
        return text
