from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from agi_memory import FindingStore, MemoryRecall, MemoryRecallConfig, MemoryRecallInput, taught_fact_text


class TaughtFactTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.store = FindingStore(Path(self._folder.name) / "findings.sqlite3")

    def tearDown(self) -> None:
        self._folder.cleanup()

    def test_teaching_phrases_are_recognised_and_questions_are_not(self) -> None:
        self.assertEqual(taught_fact_text("remember that my main site is North"), "my main site is North")
        self.assertEqual(taught_fact_text("Please remember: the depot opens at 7am."), "the depot opens at 7am.")
        self.assertEqual(taught_fact_text("Remember, Dana Reyes runs receiving"), "Dana Reyes runs receiving")
        for message in ("remember what the North tank holds?", "How do I remember passwords?", "remembering is hard", "remember"):
            self.assertIsNone(taught_fact_text(message), message)

    def test_facts_are_stored_once_listed_and_forgotten(self) -> None:
        first = self.store.teach("My main site is North.")
        again = self.store.teach("  My main   site is North. ")
        self.assertEqual(first.fact_id, again.fact_id)
        self.assertEqual([fact.text for fact in self.store.facts()], ["My main site is North."])
        self.assertTrue(self.store.forget_fact(first.fact_id))
        self.assertFalse(self.store.forget_fact(first.fact_id))
        self.assertEqual(self.store.facts(), [])

    def test_only_facts_about_the_question_are_related(self) -> None:
        site = self.store.teach("My main site is North.")
        self.store.teach("Dana Reyes runs receiving at the depot.")
        related = self.store.related_facts("How much stock is at my main site?")
        self.assertEqual([fact.fact_id for fact in related], [site.fact_id])
        self.assertEqual(self.store.related_facts("When was the ferry chartered?"), [])

    def test_recall_offers_related_facts_as_their_own_source(self) -> None:
        fact = self.store.teach("My main site is North.")
        tool = MemoryRecall(self.store, MemoryRecallConfig(roots={}))
        out = asyncio.run(tool.run(MemoryRecallInput(query="Which is my main site?")))
        self.assertEqual(len(out.passages), 1)
        passage = out.passages[0]
        self.assertEqual(passage.source_type, "taught")
        self.assertEqual(passage.source_id, f"taught:fact-{fact.fact_id}")
        self.assertEqual(passage.excerpt, "My main site is North.")
        self.assertEqual(passage.metadata["fact_id"], fact.fact_id)


if __name__ == "__main__":
    unittest.main()
