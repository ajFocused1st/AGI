"""Each sentence's citations must mention that sentence's names or numbers."""

from __future__ import annotations

import unittest

from agi_contracts import Citation, EvidenceReference
from agi_evaluation import RuleBasedEvaluator, drop_misplaced_citations, misplaced_citations

GOAL = (
    "Which thinker is the field theory of power visualization inspired by? Then search the "
    "web for the title and publication year of that thinker's book on power."
)
FILE = EvidenceReference(
    source_id="documents1:power.html",
    source_path="field_theory.html",
    locator="lines 7-17",
    excerpt="Conceptual model inspired by Thomas E. Wartenberg's field / situated conception of power.",
    metadata={"source_type": "document"},
)
ESSAY = EvidenceReference(
    source_id="web:aeon",
    source_path="https://aeon.co/essays/foucault",
    locator="aeon.co",
    excerpt="Discipline and Punish (1975) and The History of Sexuality (1976) are Foucault's sources.",
    metadata={"source_type": "web"},
)
SHELF = EvidenceReference(
    source_id="web:goodreads",
    source_path="https://www.goodreads.com/book/show/880239",
    locator="goodreads.com",
    excerpt="The Forms of Power by Thomas E. Wartenberg. First published January 1, 1990.",
    metadata={"source_type": "web"},
)
EVIDENCE = [FILE, ESSAY, SHELF]
CITATIONS = [
    Citation(evidence_id=item.evidence_id, label=f"{item.source_path} ({item.locator})") for item in EVIDENCE
]
F, E, S = (f"[{citation.label}]" for citation in CITATIONS)


class MisplacedCitationTests(unittest.TestCase):
    def test_a_sentence_whose_only_source_never_mentions_its_facts_is_reported(self) -> None:
        answer = f"The visualization is inspired by Thomas E. Wartenberg. {E}"
        self.assertEqual(len(misplaced_citations(GOAL, answer, EVIDENCE, CITATIONS)), 1)

    def test_a_stray_label_beside_a_fitting_one_is_removed_not_reported(self) -> None:
        answer = (
            f"The visualization is inspired by Thomas E. Wartenberg. {F} {E}\n\n"
            f"The book was first published in January 1990. {F} {S}"
        )
        self.assertEqual(misplaced_citations(GOAL, answer, EVIDENCE, CITATIONS), [])
        cleaned, removed = drop_misplaced_citations(GOAL, answer, EVIDENCE, CITATIONS)
        self.assertEqual(sorted(removed), sorted([E[1:-1], F[1:-1]]))
        self.assertEqual(
            cleaned,
            f"The visualization is inspired by Thomas E. Wartenberg. {F}\n\n"
            f"The book was first published in January 1990. {S}",
        )

    def test_fitting_citations_question_words_and_computed_totals_are_left_alone(self) -> None:
        for answer in (
            f"The visualization is inspired by Thomas E. Wartenberg. {F}",
            f"The book was first published in 1990. {S}",
            f"The field theory of power visualization is about power. {E}",  # only the question's words
            f"Together the two figures make 2965. {F}",  # a number no source holds
        ):
            self.assertEqual(misplaced_citations(GOAL, answer, EVIDENCE, CITATIONS), [], answer)
            self.assertEqual(drop_misplaced_citations(GOAL, answer, EVIDENCE, CITATIONS)[1], [], answer)

    def test_an_uncited_paragraph_is_not_charged_to_the_next_citation(self) -> None:
        answer = f"Foucault wrote Discipline and Punish in 1975.\n\nWartenberg inspired the model. {F}"
        self.assertEqual(misplaced_citations(GOAL, answer, EVIDENCE, CITATIONS), [])

    def test_the_grader_fails_an_answer_with_an_unsupported_sentence(self) -> None:
        check = RuleBasedEvaluator._document_claim_support(
            goal=GOAL,
            answer=f"The visualization is inspired by Thomas E. Wartenberg. {F}\n\nIt appeared in 1975. {F}",
            evidence=EVIDENCE,
            citations=CITATIONS,
        )
        self.assertFalse(check[0])
        self.assertIn("does not mention its sentence's facts", check[1])


if __name__ == "__main__":
    unittest.main()
