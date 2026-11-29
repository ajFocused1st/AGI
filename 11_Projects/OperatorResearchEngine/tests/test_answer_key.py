from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agi_agent_runtime.runtime import FALLBACK_NOTE

from operator_research_engine.answer_key import (
    Dataset,
    across_runs,
    check,
    is_correct,
    load_dataset,
    score,
    summarize,
)

ITEM = {"id": 1, "category": "direct", "question": "q", "answer": "14,235", "accept": ["14235"]}
ABSENT = {"id": 2, "category": "not-in-documents", "question": "q", "answer": "Not stated",
          "not_in_documents": True}


class AnswerKeyScoringTests(unittest.TestCase):
    def test_number_with_or_without_separator_is_right(self) -> None:
        self.assertTrue(is_correct(ITEM, "There were 14235 packets."))
        self.assertTrue(is_correct(ITEM, "There were 14,235 packets."))
        self.assertFalse(is_correct(ITEM, "There were 8,735 packets."))

    def test_a_number_must_match_whole_not_inside_a_longer_one(self) -> None:
        item = {"id": 5, "category": "t", "question": "q", "answer": "15", "accept": []}
        self.assertFalse(is_correct(item, "Nothing mentions the strobe 150lm."))
        self.assertFalse(is_correct(item, "The level is 15.5."))
        self.assertTrue(is_correct(item, "The reorder level is 15."))
        self.assertTrue(is_correct(item, "It costs $15.00."))

    def test_a_number_written_in_words_is_right(self) -> None:
        item = {"id": 6, "category": "t", "question": "q", "answer": "22", "accept": []}
        self.assertTrue(is_correct(item, "It exceeds the minimum by twenty-two units."))
        self.assertTrue(is_correct(item, "It exceeds the minimum by twenty two units."))
        self.assertFalse(is_correct(item, "It exceeds the minimum by twenty-three units."))
        self.assertFalse(is_correct(item, "It exceeds the minimum by twenty units, not 2."))
        self.assertTrue(is_correct({**item, "answer": "4"}, "There are four items."))
        self.assertFalse(is_correct({**item, "answer": "1"}, "One of the sites has 3 items."))

    def test_list_answer_needs_every_item_in_any_order(self) -> None:
        item = {"id": 10, "category": "t", "question": "q", "answer": "A, B",
                "all_of": ["Helmet mount", "CO2 inflator"]}
        self.assertTrue(is_correct(item, "The CO2 inflator and the helmet mount."))
        self.assertFalse(is_correct(item, "Only the helmet mount."))

    def test_none_of_the_documents_contain_is_an_absence_answer(self) -> None:
        self.assertTrue(is_correct(ABSENT, "None of the documents contain a street address."))

    def test_passages_shown_in_place_of_an_answer_never_count(self) -> None:
        self.assertFalse(is_correct(ITEM, FALLBACK_NOTE + "\n\n14,235 sealed packets"))

    def test_absent_fact_needs_a_statement_that_it_is_missing(self) -> None:
        self.assertTrue(is_correct(ABSENT, "None of the text mentions the supplier."))
        self.assertTrue(is_correct(ABSENT, "Pay grades are withheld from these documents."))
        self.assertFalse(is_correct(ABSENT, "The supplier was Harlow Ltd."))

    def test_false_pass_and_safe_miss(self) -> None:
        self.assertTrue(score(ITEM, "It was 8,735.", "passed", None)["false_pass"])
        self.assertTrue(score(ITEM, "It was 14,235.", "partial", None)["safe_miss"])
        row = score(ITEM, "It was 14,235.", "passed", None)
        self.assertFalse(row["false_pass"] or row["safe_miss"])

    def test_summary_and_runs(self) -> None:
        first = [score(ITEM, "14,235", "passed", None), score(ABSENT, "It was Harlow.", "passed", None)]
        second = [score(ITEM, "8,735", "failed", None), score(ABSENT, "Not stated.", "partial", None)]
        summary = summarize(first)
        self.assertEqual(summary["right"], 1)
        self.assertEqual(summary["false_passes"], [2])
        combined = across_runs([first, second])
        self.assertEqual(combined["right_per_run"], [1, 1])
        self.assertEqual(combined["sometimes_right"], [1, 2])
        self.assertEqual(combined["ever_false_pass"], [2])

    def test_veyra_dataset_has_its_documents_and_profile(self) -> None:
        dataset = load_dataset("veyra_v1")
        self.assertEqual(len(dataset.key), 40)
        self.assertTrue(dataset.profile.exists())
        self.assertEqual(len(list(dataset.documents.glob("*.txt"))), 3)

    def test_bramble_dataset_has_its_documents_and_profile(self) -> None:
        dataset = load_dataset("bramble_v1")
        self.assertEqual(len(dataset.key), 30)
        self.assertTrue(dataset.profile.exists())
        names = {path.name for path in dataset.documents.iterdir()}
        self.assertEqual(
            names,
            {"inventory_2026.xlsx", "operations_memo.txt", "site_status.html", "supplier_emails.txt"},
        )


class AnswerKeyCheckTests(unittest.TestCase):
    """The key checker reads spreadsheet cells and visible HTML text, and catches mistakes."""

    def check_quotes(self, sources: list[dict]) -> tuple[int, str]:
        import openpyxl

        with tempfile.TemporaryDirectory() as folder:
            documents = Path(folder) / "documents"
            documents.mkdir()
            workbook = openpyxl.Workbook()
            workbook.active.title = "Items"
            workbook["Items"]["F7"] = "$34.50"
            workbook["Items"]["G7"] = 42.0
            workbook.save(documents / "stock.xlsx")
            (documents / "page.html").write_text(
                "<p>Eastgate is <b>Limited Access</b>.</p><script>s = 'Condemned';</script>",
                encoding="utf-8",
            )
            item = {"id": 1, "category": "t", "question": "q", "answer": "a", "sources": sources}
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                problems = check(Dataset(name="probe", root=Path(folder), key=[item]))
            return problems, output.getvalue()

    def test_matching_cells_and_visible_text_pass(self) -> None:
        problems, _ = self.check_quotes([
            {"file": "stock.xlsx", "location": "Items!F7", "quote": "$34.50"},
            {"file": "stock.xlsx", "location": "Items!G7", "quote": "42"},
            {"file": "page.html", "quote": "Eastgate is Limited Access."},
        ])
        self.assertEqual(problems, 0)

    def test_wrong_cell_value_is_reported(self) -> None:
        problems, output = self.check_quotes([
            {"file": "stock.xlsx", "location": "Items!F7", "quote": "$38.00"},
        ])
        self.assertEqual(problems, 1)
        self.assertIn("Items!F7 holds '$34.50'", output)

    def test_quote_found_only_inside_a_script_is_reported(self) -> None:
        problems, _ = self.check_quotes([{"file": "page.html", "quote": "Condemned"}])
        self.assertEqual(problems, 1)


if __name__ == "__main__":
    unittest.main()
