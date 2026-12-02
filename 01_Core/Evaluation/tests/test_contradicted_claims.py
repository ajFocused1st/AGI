"""An answer may not state the opposite of the passage it cites."""

from __future__ import annotations

import unittest

from agi_contracts import Citation, EvidenceReference
from agi_evaluation.evaluator import contradicted_claims


def source(text: str, locator: str = "lines 1-3") -> EvidenceReference:
    return EvidenceReference(
        source_id="documents1:notes.md",
        source_path="notes.md",
        locator=locator,
        excerpt=text,
        metadata={"source_type": "document"},
    )


def check(goal: str, answer: str, text: str) -> list[str]:
    item = source(text)
    citation = Citation(evidence_id=item.evidence_id, label="notes.md (lines 1-3)")
    return contradicted_claims(goal, f"{answer} [notes.md (lines 1-3)]", [item], [citation])


BRIDGE = "The Harrow footbridge was never finished; work stopped in 1998 when the funds ran out."
APPROVAL = "Purchases under $500 do not require a steward's approval from the finance office."


class ContradictedClaimTests(unittest.TestCase):
    def test_an_answer_stating_the_opposite_of_its_source_is_caught(self) -> None:
        self.assertEqual(
            len(check("Was the Harrow footbridge finished?", "The Harrow footbridge was finished in 1998.", BRIDGE)), 1
        )
        self.assertEqual(
            len(
                check(
                    "Do small purchases need approval?",
                    "Purchases under $500 require a steward's approval from the finance office.",
                    APPROVAL,
                )
            ),
            1,
        )

    def test_an_answer_agreeing_with_its_source_passes(self) -> None:
        for goal, answer, text in (
            ("Was the Harrow footbridge finished?", "The Harrow footbridge was never finished.", BRIDGE),
            (
                "Do small purchases need approval?",
                "Purchases under $500 do not need a steward's approval from the finance office.",
                APPROVAL,
            ),
            (
                "Are salaries public?",
                "Individual salaries and personal pay grades are withheld from the public handbook.",
                "The Archive does not publish individual salaries or personal pay grades in this public handbook.",
            ),
            (
                "What did the spring review find?",
                "The spring review found the new terminal lighting improved night boarding.",
                "The spring review concluded that the new terminal lighting improved night boarding "
                "without changing the number of staff.",
            ),
        ):
            self.assertEqual(check(goal, answer, text), [], answer)

    def test_a_negation_in_another_clause_does_not_count(self) -> None:
        answer = "Unit analysis is very effective for the problems met in introductory chemistry."
        text = "Unit analysis cannot solve every problem, but it is very effective for the problems we meet in introductory chemistry."
        self.assertEqual(check("Is unit analysis useful?", answer, text), [])


if __name__ == "__main__":
    unittest.main()
