"""An answer may not vouch for a quotation that a source, right beside it, doubts."""

from __future__ import annotations

import unittest

from agi_contracts import EvidenceReference
from agi_evaluation.evaluator import disputed_quotes

QUOTE = "Logic will get you from A to B. Imagination will take you everywhere."
DOUBTING = EvidenceReference(
    source_id="web:quotes",
    source_path="https://quotes.example.org/einstein",
    locator="quotes.example.org",
    excerpt=(
        "Why it's doubtful: No source before the 1990s, when it began circulating online. "
        f"The Ultimate Quotable Einstein lists it under Probably… {QUOTE} Imagination is more "
        "important than knowledge. Interview with George Sylvester Viereck, 1929."
    ),
    metadata={"source_type": "web"},
)
BOLTED = EvidenceReference(
    source_id="web:quotle",
    source_path="https://quotle.example.org/imagination",
    locator="quotle.example.org",
    excerpt=f"Yes, Einstein said the 1929 line. Often bolted on: “{QUOTE}” spurious add-on.",
    metadata={"source_type": "web"},
)
TEXTBOOK = EvidenceReference(
    source_id="documents1:chem.pdf",
    source_path="chem.pdf",
    locator="page 44",
    excerpt=f"“{QUOTE}” Albert Einstein, German-Swiss-American Physicist (1879–1955)",
    metadata={"source_type": "document"},
)


class DisputedQuoteTests(unittest.TestCase):
    def test_vouching_for_a_quote_a_source_doubts_fails(self) -> None:
        for evidence in ([TEXTBOOK, DOUBTING], [TEXTBOOK, BOLTED]):
            answer = f"Web search confirms Einstein said '{QUOTE}' in a 1929 interview."
            self.assertEqual(len(disputed_quotes(answer, evidence)), 1)

    def test_reporting_the_doubt_passes(self) -> None:
        for answer in (
            f"The textbook attributes '{QUOTE}' to Albert Einstein.",
            f"The textbook credits Einstein with '{QUOTE}', but web sources say there is no source "
            "before the 1990s, so the attribution is doubtful.",
            f"Quote researchers say '{QUOTE}' was probably not said by Einstein.",
        ):
            self.assertEqual(disputed_quotes(answer, [TEXTBOOK, DOUBTING, BOLTED]), [], answer)

    def test_a_quote_no_source_doubts_may_be_affirmed(self) -> None:
        answer = f"The textbook confirms the quote '{QUOTE}' and credits Einstein."
        self.assertEqual(disputed_quotes(answer, [TEXTBOOK]), [])


if __name__ == "__main__":
    unittest.main()
