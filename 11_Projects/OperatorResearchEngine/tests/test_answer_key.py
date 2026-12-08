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

    def test_a_crash_is_never_right_even_if_its_error_text_holds_the_number(self) -> None:
        item = {"id": 3, "category": "metric", "question": "q", "answer": "7490", "number": 7490.0}
        error = "RuntimeExecutionError: run budget exhausted; run_id=60100ae0-7490-485d-baab"
        row = score(item, error, "crashed", None)
        self.assertFalse(row["correct"])
        self.assertFalse(score({**ITEM}, "RuntimeError: 14,235", "crashed", None)["correct"])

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

    def test_numeric_key_accepts_rounding_and_scale_but_only_in_the_lead(self) -> None:
        money = {"id": 7, "category": "metric", "question": "q", "answer": "$1577.00", "number": 1577.0}
        self.assertTrue(is_correct(money, "Capital expenditure was $1,577 million in FY2018."))
        self.assertTrue(is_correct(money, "It was about $1.58 billion."))
        self.assertTrue(is_correct(money, "It was $1,570 million."))  # within 1%
        self.assertFalse(is_correct(money, "It was $1,450 million."))
        self.assertFalse(is_correct(money, "It was $1,450 million.\n\nOperating cash flow was $1,577 million."))
        self.assertFalse(is_correct(money, FALLBACK_NOTE + "\n\n$1,577 million"))
        ratio = {"id": 8, "category": "metric", "question": "q", "answer": "0.7", "number": 0.7}
        self.assertTrue(is_correct(ratio, "The quick ratio was 0.66."))
        self.assertFalse(is_correct(ratio, "The quick ratio was 0.64."))
        percent = {"id": 9, "category": "metric", "question": "q", "answer": "-1.2%", "number": -1.2}
        self.assertTrue(is_correct(percent, "Margin fell by 1.2% year over year."))
        self.assertTrue(is_correct(percent, "The change was -0.012."))
        self.assertFalse(is_correct(percent, "Margin fell by 2.1%."))

    def test_an_input_near_the_key_is_not_the_answer(self) -> None:
        fcf = {"id": 11, "category": "metric", "question": "q", "answer": "$3215.00", "number": 3215.0}
        worked = ("Operating cash was $3,189.6 million and capex $460.8 million; free cash flow is "
                  "$3,189.6 - 460.8 = $2,728.8 million.")
        self.assertFalse(is_correct(fcf, worked))
        self.assertTrue(is_correct(fcf, worked.replace("$2,728.8", "$3,215.0")))
        missing = ("The evidence does not contain EBITDA; it gives only net income ($3,190 million) and "
                   "depreciation ($2,763 million).")
        self.assertFalse(is_correct(fcf, missing))

    def test_dates_pages_and_citation_ids_are_not_the_answer(self) -> None:
        total = {"id": 12, "category": "metric", "question": "q", "answer": "$59268.00", "number": 59268.0}
        self.assertTrue(is_correct(total, "Total assets were $59,268 million as of August 29, 2021."))
        self.assertTrue(is_correct(total, "Total assets were $59,268 million in 2021 [COSTCO_2021_10K.pdf (page 37)]."))
        self.assertTrue(is_correct(total, "Total assets (evidence_id: 1375e1e9-3c07-53ed-b357-72b04b85c7fd) were $59,268 million."))
        restated = {"id": 13, "category": "metric", "question": "q", "answer": "$4.60", "number": 4.6}
        self.assertTrue(is_correct(restated, "Capital spending was $4,625 million (about $4.6 billion)."))

    def test_external_dataset_is_found_outside_the_repo_with_its_own_profile(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "unseen_v1"
            (root / "documents").mkdir(parents=True)
            (root / "answer_key.jsonl").write_text(json.dumps(ITEM) + "\n", encoding="utf-8")
            (root / "profile.yaml").write_text("id: x\n", encoding="utf-8")
            dataset = load_dataset("unseen_v1", external_root=Path(folder))
            self.assertEqual(dataset.root, root)
            self.assertEqual(dataset.profile, root / "profile.yaml")
            self.assertEqual(len(dataset.key), 1)
        # Repo datasets still win and keep their shared profile.
        self.assertEqual(load_dataset("veyra_v1").profile.name, "researcher_veyra.yaml")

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
