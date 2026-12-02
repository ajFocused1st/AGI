"""Plans are checked before use, and values are kept only when their passage states them."""

from __future__ import annotations

import unittest
from decimal import Decimal

from agi_cognition import PlanError, expression_for, read_plan, verify_slot

PLAN = {
    "formula": "qty_a * price_a + qty_b * price_b + fee",
    "slots": [
        {"name": "qty_a", "describe": "quantity of lamp A ordered", "search": "order lamp A quantity"},
        {"name": "price_a", "describe": "unit price of lamp A", "search": "lamp A unit price"},
        {"name": "qty_b", "describe": "quantity of lamp B ordered"},
        {"name": "price_b", "describe": "unit price of lamp B"},
        {"name": "fee", "describe": "corrected delivery fee"},
    ],
}


class CompositionTests(unittest.TestCase):
    def test_a_valid_plan_is_read(self) -> None:
        plan = read_plan(PLAN)
        self.assertEqual([slot.name for slot in plan.slots], ["qty_a", "price_a", "qty_b", "price_b", "fee"])
        self.assertEqual(plan.slots[2].search, "quantity of lamp B ordered")  # describe doubles as the search

    def test_bad_plans_are_refused_with_a_reason(self) -> None:
        bad = [
            {"formula": "qty_a * price_a + tax", "slots": PLAN["slots"][:2]},  # undeclared name
            {"formula": "qty_a * 2", "slots": PLAN["slots"][:2]},  # declared but unused
            {"formula": "__import__('os')", "slots": PLAN["slots"][:1]},  # not arithmetic
            {"formula": "a", "slots": [{"name": "A B", "describe": "x"}]},  # bad name
            {"formula": "", "slots": PLAN["slots"]},
            "not a plan",
        ]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(PlanError):
                read_plan(raw)

    def test_values_must_be_in_their_passage(self) -> None:
        row = "Row 40 | Item Code: B-2 | Unit Price: 6.5 | Qty: 1,184"
        self.assertEqual(verify_slot("6.5", row), Decimal("6.5"))
        self.assertEqual(verify_slot("$1,184", row), Decimal("1184"))
        self.assertIsNone(verify_slot("54", row))  # a guess from another row
        self.assertIsNone(verify_slot("about six", row))

    def test_the_expression_uses_verified_values_only(self) -> None:
        plan = read_plan(PLAN)
        values = {"qty_a": Decimal(60), "price_a": Decimal("56"), "qty_b": Decimal(100), "price_b": Decimal("6.5"), "fee": Decimal(195)}
        self.assertEqual(expression_for(plan, values), "60 * 56 + 100 * 6.5 + 195")
        del values["fee"]
        with self.assertRaises(PlanError):
            expression_for(plan, values)


if __name__ == "__main__":
    unittest.main()
