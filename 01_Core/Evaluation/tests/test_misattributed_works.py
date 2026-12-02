"""A title credited to someone must be credited to them by a source that holds the title."""

from __future__ import annotations

import unittest

from agi_contracts import EvidenceReference
from agi_evaluation.evaluator import misattributed_works

SCHOLAR = EvidenceReference(
    source_id="web:scholar",
    source_path=(
        "https://scholar.google.com/scholar_lookup?title=A+field+theoretical+conception+of+power"
        "&author=D.+Cartwright&publication_year=1959"
    ),
    locator="scholar.google.com",
    excerpt="D Cartwright - Studies in social power, 1959. The basic thesis of this book holds ...",
    metadata={"source_type": "web"},
)
DOCUMENT = EvidenceReference(
    source_id="documents1:power.html",
    source_path="power.html",
    locator="lines 7-17",
    excerpt="Conceptual model inspired by Thomas E. Wartenberg's field / situated conception of power.",
    metadata={"source_type": "document"},
)
BOOK = EvidenceReference(
    source_id="web:press",
    source_path="https://press.example.org/forms-of-power",
    locator="press.example.org",
    excerpt="The Forms of Power: From Domination to Transformation, by Thomas E. Wartenberg (1990).",
    metadata={"source_type": "web"},
)
EVIDENCE = [SCHOLAR, DOCUMENT, BOOK]


class MisattributedWorksTests(unittest.TestCase):
    def test_a_title_credited_to_someone_its_source_does_not_name_fails(self) -> None:
        for answer in (
            "Wartenberg's book on power is titled 'A Field Theoretical Conception of Power'.",
            "'A Field Theoretical Conception of Power' by Thomas E. Wartenberg appeared in 1959.",
            "The book by Wartenberg is called \"A Field Theoretical Conception of Power\".",
        ):
            self.assertEqual(len(misattributed_works(answer, EVIDENCE)), 1, answer)

    def test_a_title_credited_to_the_named_author_passes(self) -> None:
        for answer in (
            "Cartwright's study is titled 'A Field Theoretical Conception of Power'.",
            "'A Field Theoretical Conception of Power' by D. Cartwright appeared in 1959.",
            "Wartenberg's book is 'The Forms of Power: From Domination to Transformation' (1990).",
        ):
            self.assertEqual(misattributed_works(answer, EVIDENCE), [], answer)

    def test_titles_no_source_holds_and_plain_sentences_are_left_alone(self) -> None:
        for answer in (
            "Wartenberg's book is 'An Unlisted Title About Power'.",
            "The model is inspired by Thomas E. Wartenberg's situated conception of power.",
        ):
            self.assertEqual(misattributed_works(answer, EVIDENCE), [], answer)


if __name__ == "__main__":
    unittest.main()
