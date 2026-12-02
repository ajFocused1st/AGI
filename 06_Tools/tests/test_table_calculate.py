"""Totals, counts and extremes over spreadsheet rows are computed by the host, exactly."""

from __future__ import annotations

import asyncio
import io
import tempfile
import unittest
from pathlib import Path

from agi_contracts import ToolRequest
from agi_tools import (
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    SearchRoot,
    TableCalculate,
    TableCalculateInput,
    ToolInputError,
    ToolRegistry,
)
from agi_tools import document_text


def _workbook() -> bytes:
    import openpyxl

    workbook = openpyxl.Workbook()
    items = workbook.active
    items.title = "Items"
    items["A1"] = "Depot stock"
    for column, name in enumerate(["Code", "Category", "Site", "Unit Price", "Qty on Hand"], start=1):
        items.cell(row=3, column=column, value=name)
    rows = [
        ("P-1", "Pumps", "North", "$40.00", 10),
        ("P-2", "Pumps", "South", "$55.50", 7),
        ("V-1", "Valves", "North", "$12.25", 30),
        ("V-2", "Valves", "East", "$9.00", "n/a"),
        ("Subtotal - Pumps and Valves", None, None, None, 47),
        ("H-1", "Hoses", "North", "$3.00", 200),
    ]
    for offset, row in enumerate(rows):
        for column, value in enumerate(row, start=1):
            if value is not None:
                items.cell(row=4 + offset, column=column, value=value)
    suppliers = workbook.create_sheet("Suppliers")
    for column, name in enumerate(["Supplier", "Contact", "Lead Days"], start=1):
        suppliers.cell(row=1, column=column, value=name)
    for supplier in (["Acme Flow", "R. Ito", 9], ["Delta Seal", "M. Diaz", 14], ["Brook Tools", "J. Moss", 5], ["Cove Parts", "A. Lund", 7]):
        suppliers.append(supplier)
    out = io.BytesIO()
    workbook.save(out)
    return out.getvalue()


@unittest.skipUnless(document_text.XLSX_SUPPORTED, "openpyxl is not installed")
class TableCalculateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        root = Path(self._directory.name)
        (root / "stock.xlsx").write_bytes(_workbook())
        (root / "notes.txt").write_text("Pumps are serviced monthly.\n", encoding="utf-8")
        self.reader = ReadOnlyFileReader(
            ReadOnlyFileReaderConfig(roots=(SearchRoot(label="documents1", path=root),))
        )
        self.tool = TableCalculate(self.reader)

    def tearDown(self) -> None:
        self._directory.cleanup()

    def _run(self, **arguments: object):
        payload = {"root_label": "documents1", "relative_path": "stock.xlsx", **arguments}
        return asyncio.run(self.tool.run(TableCalculateInput.model_validate(payload)))

    def test_sum_over_rows_matching_any_listed_value(self) -> None:
        out = self._run(operation="sum", column="qty on hand", where={"category": ["Pumps", "Valves"]})

        self.assertEqual(out.value, 47)
        self.assertEqual(out.sheet, "Items")
        self.assertEqual(out.column, "Qty on Hand")
        # The row with "n/a" matched but has no number; it is reported, not counted as 0.
        self.assertEqual(out.rows_matched, 4)
        self.assertEqual(out.rows_without_number, [7])
        self.assertIn("= 47", out.summary)
        self.assertIn("Category is Pumps or Valves", out.summary)

    def test_total_rows_are_left_out_so_nothing_is_counted_twice(self) -> None:
        out = self._run(operation="sum", column="Qty on Hand")

        self.assertEqual(out.value, 247)  # 10 + 7 + 30 + 200, not + 47 again
        self.assertEqual(out.total_rows_left_out, [8])

    def test_filters_on_several_columns_must_all_hold(self) -> None:
        out = self._run(operation="count", where={"Category": ["Pumps", "Valves"], "Site": ["North"]})

        self.assertEqual(out.value, 2)
        self.assertTrue(out.summary.startswith("Count = 2"))

    def test_money_values_and_average(self) -> None:
        out = self._run(operation="average", column="Unit Price", where={"Category": ["pump"]})

        self.assertEqual(out.value, 47.75)

    def test_two_columns_multiplied_row_by_row(self) -> None:
        out = self._run(operation="sum", column="Unit Price * Qty on Hand", where={"Category": ["Pumps"]})

        self.assertEqual(out.value, 788.5)  # 40 * 10 + 55.5 * 7
        self.assertEqual(out.column, "Unit Price * Qty on Hand")
        self.assertEqual(self._run(operation="sum", column="unit price x qty on hand", where={"Code": ["P-1"]}).value, 400)
        self.assertIn("(row 4)", self._run(operation="sum", column="Qty on Hand", where={"Code": ["P-1"]}).summary)

    def test_highest_value_names_the_row_that_holds_it(self) -> None:
        out = self._run(operation="max", column="Unit Price")

        self.assertEqual(out.value, 55.5)
        self.assertEqual(len(out.extreme_rows), 1)
        self.assertIn("Code: P-2", out.extreme_rows[0])
        self.assertIn("held by", out.summary)

    def test_sheet_is_found_from_the_column_name(self) -> None:
        self.assertEqual(self._run(operation="sum", column="Lead Days").value, 35)

    def test_wrong_names_are_reported_with_the_names_that_exist(self) -> None:
        with self.assertRaisesRegex(ToolInputError, "Columns by sheet are: Items: Code, Category"):
            self._run(operation="sum", column="Units")
        with self.assertRaisesRegex(ToolInputError, "values in that column include: Hoses, Pumps, Valves"):
            self._run(operation="sum", column="Qty on Hand", where={"Category": ["Gaskets"]})
        with self.assertRaisesRegex(ToolInputError, "sheets are: Items, Suppliers"):
            self._run(operation="count", sheet="Orders")
        with self.assertRaisesRegex(ToolInputError, "needs a column"):
            self._run(operation="sum")

    def test_text_files_are_refused_before_dispatch(self) -> None:
        notes = TableCalculateInput.model_validate(
            {"root_label": "documents1", "relative_path": "notes.txt", "operation": "count"}
        )
        self.assertTrue(any("only on spreadsheets" in reason for reason in self.tool.preflight(notes)))
        sheet = TableCalculateInput.model_validate(
            {"root_label": "documents1", "relative_path": "stock.xlsx", "operation": "count"}
        )
        self.assertEqual(self.tool.preflight(sheet), [])

    def test_a_file_without_table_rows_is_refused(self) -> None:
        with self.assertRaisesRegex(ToolInputError, "no spreadsheet rows"):
            self._run(operation="count", relative_path="notes.txt")

    def test_paths_outside_the_roots_never_reach_the_file_system(self) -> None:
        with self.assertRaises(ValueError):
            TableCalculateInput(root_label="documents1", relative_path="../stock.xlsx", operation="count")
        unknown = TableCalculateInput(root_label="other", relative_path="stock.xlsx", operation="count")
        self.assertTrue(self.tool.preflight(unknown))

    def test_runs_through_the_registry_with_the_read_permission(self) -> None:
        registry = ToolRegistry()
        registry.register(self.tool)
        request = ToolRequest(
            tool_name="table_calculate",
            arguments={
                "root_label": "documents1",
                "relative_path": "stock.xlsx",
                "operation": "sum",
                "column": "Qty on Hand",
                "where": {"Site": ["North"]},
            },
        )

        denied, _ = asyncio.run(registry.execute(request, granted_permissions=set()))
        decision, result = asyncio.run(
            registry.execute(request, granted_permissions={"filesystem.read.readonly"})
        )

        self.assertFalse(denied.allowed)
        self.assertTrue(decision.allowed)
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.output["value"], 240)


if __name__ == "__main__":
    unittest.main()
