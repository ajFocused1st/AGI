"""Confidence follows what the run did, not what the model says about itself."""

from __future__ import annotations

import unittest

from agi_cognition import RunSignals, assess


def signals(**changes) -> RunSignals:
    base = dict(
        verdict="passed", answer_source="model", grounded=True, cited_document_sources=1,
        cited_web_sources=0, cited_computed=False, states_absence=False, repaired=False,
        composed=False, corrections_seen=False, failed_checks=(),
    )
    return RunSignals(**(base | changes))


class ConfidenceTests(unittest.TestCase):
    def test_a_direct_cited_pass_is_high(self) -> None:
        result = assess(signals())
        self.assertEqual(result.level, "high")
        self.assertIn("cites 1 document source(s)", result.reasons)

    def test_failures_fallbacks_and_uncited_answers_are_low(self) -> None:
        self.assertEqual(assess(signals(verdict="failed", failed_checks=("document_evidence_support",))).level, "low")
        self.assertEqual(assess(signals(answer_source="host_fallback")).level, "low")
        self.assertEqual(assess(signals(cited_document_sources=0)).level, "low")

    def test_caution_signals_make_it_medium(self) -> None:
        for changes in (
            {"verdict": "partial"},
            {"states_absence": True},
            {"repaired": True},
            {"cited_document_sources": 0, "cited_web_sources": 2},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(assess(signals(**changes)).level, "medium")

    def test_a_composed_calculation_counts_as_direct(self) -> None:
        result = assess(signals(repaired=True, composed=True, cited_computed=True))
        self.assertEqual(result.level, "high")
        self.assertIn("composed from values each checked against its passage", result.reasons)


if __name__ == "__main__":
    unittest.main()
