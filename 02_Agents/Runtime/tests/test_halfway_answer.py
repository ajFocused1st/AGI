"""A two-step answer that names the person but not the asked detail is caught."""

from __future__ import annotations

import unittest

from agi_agent_runtime.runtime import _halfway_answer

GOAL = "What formal position is held by the person responsible for the Lantern Audit?"


class HalfwayAnswerTests(unittest.TestCase):
    def test_a_word_that_only_points_at_the_job_does_not_count_as_stating_it(self) -> None:
        dodge = "The Lantern Audit is owned by Mira Holt. Mira Holt works the late shift for this role."
        self.assertEqual(_halfway_answer(GOAL, dodge), (["Mira Holt"], ["formal", "position"]))

    def test_stating_the_position_completes_the_answer(self) -> None:
        full = "The Lantern Audit is owned by Mira Holt, who holds the position of Records Steward."
        self.assertIsNone(_halfway_answer(GOAL, full))


if __name__ == "__main__":
    unittest.main()
