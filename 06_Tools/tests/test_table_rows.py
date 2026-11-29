"""A question that names table values gets every matching row, with the count stated."""

from __future__ import annotations

import unittest

from agi_tools.table_rows import row_matches

SHEETS = """## Sheet: Stock
Stock Inventory
Columns: Code | Name | Group | Depot | Qty | Vendor | Counted
Row 7 | Code: P-1 | Name: Gear lever | Group: Controls | Depot: North Yard | Qty: 12 | Vendor: Ardent Supply | Counted: 2026-03-03
Row 8 | Code: P-2 | Name: Gear cable | Group: Controls | Depot: South Yard | Qty: 40 | Vendor: Ardent Supply | Counted: 2026-03-03
Row 9 | Code: P-3 | Name: Brake shoe | Group: Brakes | Depot: North Yard | Qty: 9 | Vendor: Holt Parts | Counted: 2026-03-04
Row 10 | Code: P-4 | Name: Brake disc | Group: Brakes | Depot: North Yard | Qty: 15 | Vendor: Holt Parts | Counted: 2026-03-04
Row 11 | Code: P-5 | Name: Brake pad | Group: Brakes | Depot: South Yard | Qty: 30 | Vendor: Holt Parts | Counted: 2026-03-05
Row 12 | Code: P-6 | Name: Brake hose | Group: Brakes | Depot: North Yard | Qty: 22 | Vendor: Holt Parts | Counted: 2026-03-05

## Sheet: Vendors
Columns: Vendor Name | Contact | Phone
Row 2 | Vendor Name: Ardent Supply | Contact: Mira Lund | Phone: 555-0101
Row 3 | Vendor Name: Holt Parts | Contact: Jon Ek | Phone: 555-0102

## Sheet: Log
Columns: Date | Note
Row 2 | Date: 2026-03-03 | Note: Yard swept
""".splitlines()


def headings(query: str) -> list[str]:
    return [match.text.splitlines()[0] for match in row_matches(SHEETS, query)]


class RowMatchTests(unittest.TestCase):
    def test_count_question_gets_every_row_holding_all_named_values(self) -> None:
        matches = row_matches(SHEETS, "How many Brakes items are kept at North Yard?")

        self.assertEqual(matches[0].text.splitlines()[0],
                         "3 rows in sheet Stock where Group is Brakes and Depot is North Yard:")
        self.assertEqual([line.split(" | ")[0] for line in matches[0].text.splitlines()[1:]],
                         ["Row 9", "Row 10", "Row 12"])

    def test_lookup_adds_the_related_row_in_another_sheet(self) -> None:
        self.assertEqual(
            headings("Who do I call about gear levers?"),
            ["1 row in sheet Stock where Name is Gear lever:",
             "Related: 1 row in sheet Vendors sharing Ardent Supply:"],
        )

    def test_dates_never_link_rows(self) -> None:
        self.assertNotIn("Log", " ".join(headings("When was the Gear lever counted?")))

    def test_many_rows_only_when_the_question_counts_or_lists(self) -> None:
        self.assertEqual(headings("What changed for Holt Parts this month?"),
                         ["1 row in sheet Vendors where Vendor Name is Holt Parts:"])
        self.assertIn("4 rows in sheet Stock where Vendor is Holt Parts:",
                      headings("Which items does Holt Parts supply?"))

    def test_numbers_and_short_values_are_not_filters(self) -> None:
        self.assertEqual(headings("Which rows have 12 or 40?"), [])

    def test_text_without_table_rows_matches_nothing(self) -> None:
        self.assertEqual(row_matches(["# Memo", "Brakes are checked weekly."], "How many Brakes?"), [])


if __name__ == "__main__":
    unittest.main()
