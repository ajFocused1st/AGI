"""Corrections are read from any wording of the usual shapes, not from particular documents."""

from __future__ import annotations

import unittest
from decimal import Decimal

from agi_cognition import find_corrections, superseded_values


def pairs(text: str) -> list[tuple[str | None, str | None]]:
    return [
        (None if c.old is None else format(c.old, "f"), None if c.new is None else format(c.new, "f"))
        for c in find_corrections(text)
    ]


class CorrectionTests(unittest.TestCase):
    def test_withdrawn_and_replaced(self) -> None:
        text = "The interim figure of 1,450 pallets, logged on 3 May, is withdrawn and replaced by 1,392 pallets."
        self.assertEqual(pairs(text), [("1450", "1392")])

    def test_changed_from_to(self) -> None:
        self.assertEqual(pairs("The deposit was corrected from $300 to $275 after review."), [("300", "275")])

    def test_an_old_value_on_its_own(self) -> None:
        text = "The original estimate of 62 rooms is superseded and must not be quoted."
        self.assertEqual(pairs(text), [("62", None)])

    def test_a_new_value_on_its_own_needs_a_correction_context(self) -> None:
        self.assertEqual(pairs("A billing error was found; the revised fee comes down to $48."), [(None, "48")])
        self.assertEqual(pairs("The fee comes down to $48 for members."), [])

    def test_change_log_rows(self) -> None:
        row = "Row 4 | Date: 2026-02-27 | Item: Lamp | Field: Price | Previous Value: 52.00 | Current Value: 56.00"
        self.assertEqual(pairs(row), [("52", "56")])

    def test_years_and_days_are_not_corrections(self) -> None:
        self.assertEqual(pairs("The final accepted 2025 figures govern; the revised dispatch is now on April 4."), [])

    def test_plain_text_has_none(self) -> None:
        self.assertEqual(pairs("The pump moves 40 litres per minute and costs $120."), [])

    def test_superseded_values_exclude_those_also_put_in_place(self) -> None:
        texts = [
            "The figure of 94 is withdrawn and replaced by 89.",
            "A later notice: the count of 89 was itself superseded by 91.",
        ]
        self.assertEqual(superseded_values(texts), {Decimal("94")})


if __name__ == "__main__":
    unittest.main()
