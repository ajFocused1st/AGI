from __future__ import annotations

import asyncio
import hashlib
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agi_contracts import ToolRequest
from agi_memory import (
    FindingStore,
    MemoryRecall,
    MemoryRecallConfig,
    MemoryRecallInput,
    RememberedPassage,
    content_terms,
)
from agi_tools import ToolRegistry

TANK_TEXT = "# Tanks\n\n[T1] The North tank holds 4,500 litres.\n"


def document_passage(text: str = TANK_TEXT, path: str = "tanks.md") -> RememberedPassage:
    return RememberedPassage(
        source_type="document",
        source_id=f"documents1:{path}",
        source_path=path,
        excerpt="[T1] The North tank holds 4,500 litres.",
        source_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        retrieval_tool="read_only_file_search",
        retrieved_at=datetime.now(UTC),
        metadata={"relative_path": path, "line_start": 3, "line_end": 3},
    )


def web_passage(age_days: int) -> RememberedPassage:
    return RememberedPassage(
        source_type="web",
        source_id="web_pumps.example.com",
        source_path="https://pumps.example.com/north-tank",
        excerpt="The North tank was installed in 2019.",
        source_hash="a" * 64,
        retrieval_tool="web_search",
        retrieved_at=datetime.now(UTC) - timedelta(days=age_days),
        metadata={"url": "https://pumps.example.com/north-tank", "relative_path": "https://pumps.example.com/north-tank"},
    )


class MemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        base = Path(self._folder.name)
        self.documents = base / "documents"
        self.documents.mkdir()
        (self.documents / "tanks.md").write_text(TANK_TEXT, encoding="utf-8", newline="\n")
        self.store = FindingStore(base / "memory" / "findings.sqlite3")
        self.tool = MemoryRecall(self.store, MemoryRecallConfig(roots={"documents1": self.documents}))

    def tearDown(self) -> None:
        self._folder.cleanup()

    def recall(self, query: str):
        return asyncio.run(self.tool.run(MemoryRecallInput(query=query)))

    def test_terms_ignore_question_words_and_fold_plurals(self) -> None:
        self.assertEqual(content_terms("How many litres do the North tanks hold?"), {"litre", "north", "tank", "hold"})

    def test_a_similar_question_recalls_the_passage_that_answered_it(self) -> None:
        self.store.remember(
            question="How many litres does the North tank hold?",
            answer="4,500 litres.",
            run_id="run-1",
            passages=[document_passage()],
        )
        out = self.recall("What volume in litres can the North tank hold?")
        self.assertEqual(out.findings_matched, 1)
        self.assertEqual([item.excerpt for item in out.passages], ["[T1] The North tank holds 4,500 litres."])
        self.assertEqual(out.passages[0].past_question, "How many litres does the North tank hold?")

    def test_a_reworded_question_matches_through_the_remembered_passage(self) -> None:
        passage = RememberedPassage(
            source_type="web",
            source_id="web_ferries.example.com",
            source_path="https://ferries.example.com/fleet",
            excerpt="Morrow Bell has sixty-two seated places. Capacity figures refer to seats.",
            source_hash="b" * 64,
            retrieval_tool="web_search",
            retrieved_at=datetime.now(UTC),
            metadata={},
        )
        self.store.remember(
            question="How many seated passenger places does the Morrow Bell have?",
            answer="62",
            run_id="r",
            passages=[passage],
        )
        out = self.recall("What is the seating capacity of the vessel Morrow Bell?")
        self.assertEqual(len(out.passages), 1)
        self.assertEqual(self.recall("Who painted the Morrow Bell hull?").passages, [])

    def test_an_unrelated_question_recalls_nothing(self) -> None:
        self.store.remember(question="How many litres does the North tank hold?", answer="x", run_id="r", passages=[document_passage()])
        self.assertEqual(self.recall("Who repaired the South pump in March?").passages, [])

    def test_a_changed_file_is_never_recalled(self) -> None:
        self.store.remember(question="How many litres does the North tank hold?", answer="x", run_id="r", passages=[document_passage()])
        (self.documents / "tanks.md").write_text(TANK_TEXT.replace("4,500", "5,200"), encoding="utf-8", newline="\n")
        out = self.recall("How many litres does the North tank hold?")
        self.assertEqual(out.passages, [])
        self.assertEqual(out.dropped_changed_files, 1)

    def test_a_deleted_file_or_a_path_outside_the_folder_is_never_recalled(self) -> None:
        escape = document_passage(path="../outside.md")
        self.store.remember(question="How many litres does the North tank hold?", answer="x", run_id="r", passages=[escape])
        self.assertEqual(self.recall("How many litres does the North tank hold?").dropped_changed_files, 1)

    def test_old_web_results_expire(self) -> None:
        self.store.remember(
            question="When was the North tank installed?",
            answer="2019",
            run_id="r",
            passages=[web_passage(age_days=2), web_passage(age_days=90)],
        )
        out = self.recall("When was the North tank installed?")
        self.assertEqual(len(out.passages), 1)  # the two share an excerpt; the fresh one is kept
        self.store.forget(1)
        self.store.remember(question="When was the North tank installed?", answer="2019", run_id="r2", passages=[web_passage(age_days=90)])
        out = self.recall("When was the North tank installed?")
        self.assertEqual(out.passages, [])
        self.assertEqual(out.dropped_old_web_results, 1)

    def test_one_run_is_remembered_once_and_can_be_forgotten(self) -> None:
        first = self.store.remember(question="North tank litres?", answer="x", run_id="same", passages=[document_passage()])
        second = self.store.remember(question="North tank litres?", answer="x", run_id="same", passages=[document_passage()])
        self.assertEqual(first, second)
        self.assertEqual(self.store.count(), 1)
        self.assertTrue(self.store.forget(first))
        self.assertEqual(self.store.count(), 0)

    def test_nothing_is_stored_without_passages(self) -> None:
        self.assertIsNone(self.store.remember(question="q", answer="a", run_id="r", passages=[]))

    def test_runs_through_the_registry_with_its_permission(self) -> None:
        registry = ToolRegistry()
        registry.register(self.tool)
        denied, _ = asyncio.run(
            registry.execute(ToolRequest(tool_name="memory_recall", arguments={"query": "x"}), granted_permissions=set())
        )
        allowed, result = asyncio.run(
            registry.execute(ToolRequest(tool_name="memory_recall", arguments={"query": "x"}), granted_permissions={"memory.read"})
        )
        self.assertFalse(denied.allowed)
        self.assertTrue(allowed.allowed and result.success)

    def test_a_question_limited_to_another_folder_recalls_nothing_from_this_one(self) -> None:
        from agi_tools import search_scope

        self.store.remember(
            question="How many litres does the North tank hold?",
            answer="4,500 litres.",
            run_id="run-scope",
            passages=[document_passage()],
        )
        with search_scope({"contracts"}):
            self.assertEqual(self.recall("How many litres does the North tank hold?").passages, [])
        with search_scope({"documents1"}):
            self.assertEqual(len(self.recall("How many litres does the North tank hold?").passages), 1)

    def _book_passages(self) -> list[RememberedPassage]:
        def web(path: str, location: str, excerpt: str) -> RememberedPassage:
            return RememberedPassage(
                source_type="web",
                source_id=f"web_{location}",
                source_path=path,
                excerpt=excerpt,
                source_hash="c" * 64,
                retrieval_tool="web_search",
                retrieved_at=datetime.now(UTC),
                metadata={"url": path, "relative_path": path, "location": location},
            )

        return [
            web("https://aeon.co/foucault", "aeon.co", "Discipline and Punish (1975) is Foucault's central text."),
            web(
                "https://scholar.example.org/lookup?title=A+field+theoretical+conception+of+power",
                "scholar.example.org",
                "D Cartwright - Studies in social power, 1959.",
            ),
            web("https://press.example.org/forms", "press.example.org", "The Forms of Power by Thomas E. Wartenberg, 1990."),
        ]

    def test_a_finding_todays_checks_would_fail_is_not_recalled(self) -> None:
        aeon, scholar, _ = self._book_passages()
        self.store.remember(
            question="What is the title of Wartenberg's book on power?",
            answer=(
                "Wartenberg's book on power is titled 'A Field Theoretical Conception of Power'. "
                f"[{aeon.source_path} (aeon.co)] [{scholar.source_path} (scholar.example.org)]"
            ),
            run_id="wrong",
            passages=[aeon, scholar],
        )
        out = self.recall("What is the title of Wartenberg's book on power?")
        self.assertEqual(out.findings_matched, 1)
        self.assertEqual(out.passages, [])
        self.assertEqual(out.dropped_failed_recheck, 2)

    def test_a_passage_cited_only_where_it_fits_nothing_is_not_recalled(self) -> None:
        aeon, _, press = self._book_passages()
        self.store.remember(
            question="What is the title of Wartenberg's book on power?",
            answer=(
                "Thomas E. Wartenberg wrote The Forms of Power in 1990. "
                f"[{press.source_path} (press.example.org)] [{aeon.source_path} (aeon.co)]"
            ),
            run_id="right",
            passages=[aeon, press],
        )
        out = self.recall("Which book on power did Wartenberg write?")
        self.assertEqual([item.source_path for item in out.passages], [press.source_path])
        self.assertEqual(out.dropped_failed_recheck, 1)


if __name__ == "__main__":
    unittest.main()
