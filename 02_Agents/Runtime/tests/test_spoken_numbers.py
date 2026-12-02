"""Arithmetic written in words goes to the calculator, like arithmetic in digits."""

from __future__ import annotations

import unittest

from agi_agent_runtime.requirement_defaults import infer_task_requirements
from agi_agent_runtime.spoken_numbers import digits_for_number_words, spoken_arithmetic

TOOLS = ["calculator", "read_only_file_search"]


class SpokenNumberTests(unittest.TestCase):
    def test_number_words_become_digits(self) -> None:
        self.assertEqual(digits_for_number_words("five and twenty-two"), "5 and 22")
        self.assertEqual(digits_for_number_words("three hundred and five"), "305")
        self.assertEqual(digits_for_number_words("a thousand"), "1000")

    def test_operator_words_between_numbers_become_symbols(self) -> None:
        self.assertEqual(spoken_arithmetic("what is five times 8"), "what is 5 * 8")
        self.assertEqual(spoken_arithmetic("12 multiplied by four"), "12 * 4")
        self.assertEqual(spoken_arithmetic("seven divided by two"), "7 / 2")
        self.assertEqual(spoken_arithmetic("ten minus three plus one"), "10 - 3 + 1")
        self.assertEqual(spoken_arithmetic("run it three times a week"), "run it 3 times a week")

    def test_spoken_calculations_need_only_the_calculator(self) -> None:
        for goal in ("what is five times 8", "What is twenty-two plus three hundred and five?"):
            requirements = infer_task_requirements(goal, TOOLS)
            self.assertEqual(requirements.required_capabilities, ["calculator"], goal)
            self.assertFalse(requirements.requires_grounding, goal)

    def test_document_questions_with_number_words_still_search(self) -> None:
        for goal in ("How many Brakes items are stored at Eastgate Annex?", "Which one of the two tanks is older?"):
            self.assertEqual(infer_task_requirements(goal, TOOLS).required_capabilities, ["read_only_file_search"], goal)

    def test_a_story_with_its_own_numbers_needs_only_the_calculator(self) -> None:
        for goal in (
            "I had 4 ducks and two of the ducks were eaten by an alligator. One duck drowned. How many ducks were left?",
            "Sam bought 3 apples and ate one. How many apples does Sam have?",
            "A farmer has 17 sheep. All but 9 run away. How many sheep are left?",
            "My sister baked 24 cookies and gave 10 away. How many does she have?",
        ):
            self.assertEqual(infer_task_requirements(goal, TOOLS).required_capabilities, ["calculator"], goal)

    def test_questions_about_records_or_years_still_search(self) -> None:
        for goal in (
            "We had 54 units in stock and sold 20. How many are left?",
            "How many staff did the Harbor Line have in 2024 and 2025?",
            "Dana had 2 meetings in 2024. How many did she have?",
            "The Morrow Bell has 62 seats. How many seats does the Quiet Heron have?",
        ):
            self.assertIn("read_only_file_search", infer_task_requirements(goal, TOOLS).required_capabilities, goal)


if __name__ == "__main__":
    unittest.main()
