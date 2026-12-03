"""A question asking for an address, phone number or email must get one, or hear it is missing."""

from __future__ import annotations

import unittest

from agi_evaluation import unanswered_parts
from agi_evaluation.evaluator import missing_asked_contact

ADDRESS = "What is the street address of the Westside Depot warehouse?"


class AskedDetailTests(unittest.TestCase):
    def test_a_true_answer_beside_the_point_is_caught(self) -> None:
        dodge = "Westside Depot is in the Portland Metro Region and has a full-height loading dock."
        self.assertEqual(missing_asked_contact(ADDRESS, dodge), "street address")
        self.assertEqual(unanswered_parts(ADDRESS, dodge), ["street address"])

    def test_an_address_or_a_stated_gap_answers_it(self) -> None:
        for answer in (
            "Westside Depot is at 4120 NW Industrial Way, Portland.",
            "The documents do not state the street address of Westside Depot.",
            "Its mailing address is PO Box 118, Portland.",
        ):
            self.assertIsNone(missing_asked_contact(ADDRESS, answer), answer)

    def test_phone_and_email_questions(self) -> None:
        phone = "What is the phone number for the vendor of the cassette?"
        self.assertIsNone(missing_asked_contact(phone, "VeloForge Precision: 415-555-0193."))
        self.assertEqual(missing_asked_contact(phone, "The vendor is VeloForge Precision."), "phone number")
        email = "What is Dana's email address?"
        self.assertIsNone(missing_asked_contact(email, "dana.reyes@example.com"))
        self.assertEqual(missing_asked_contact(email, "Dana Reyes runs receiving."), "email address")

    def test_other_questions_are_not_judged_this_way(self) -> None:
        self.assertIsNone(missing_asked_contact("What is the unit price of the rotor?", "$34.50"))
        self.assertIsNone(missing_asked_contact("What is the IP address range of the lab?", "It is not listed."))
        self.assertIsNone(missing_asked_contact("Who runs receiving?", "Dana Reyes."))

    def test_a_clause_describing_a_noun_is_not_a_second_question(self) -> None:
        for question in (
            "In the video where Andrew Ng introduces the design patterns, what example does he use?",
            "For the person who leads the audit, what is their job title?",
            "In the year when the depot opened, what was its capacity?",
        ):
            self.assertEqual(unanswered_parts(question, "He uses a code-writing example."), [], question)
        # A real second question is still checked.
        self.assertEqual(unanswered_parts("Who said it and where was he from?", "Albert Einstein said it."), ["where"])


if __name__ == "__main__":
    unittest.main()
