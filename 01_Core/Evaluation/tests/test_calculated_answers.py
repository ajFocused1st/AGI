"""An answer built on a calculation must state the calculated result, not its own sum."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from uuid import uuid4

from agi_contracts import (
    AgentRequest,
    Citation,
    EvidenceReference,
    PermissionDecision,
    StepStatus,
    TaskPlan,
    TaskStep,
    ToolRequest,
    ToolResult,
)
from agi_evaluation import RuleBasedEvaluator


def computed(expression: str, value: float, tool: str = "calculator") -> EvidenceReference:
    return EvidenceReference(
        source_id=f"tool:{tool}",
        source_path=f"tool:{tool}",
        locator="computed result",
        excerpt=f"{expression} = {value:g}",
        metadata={"retrieval_tool": tool, "source_type": "tool_result", "value": value},
    )


def passage(text: str) -> EvidenceReference:
    return EvidenceReference(
        source_id="documents1:policy.txt",
        source_path="policy.txt",
        locator="lines 4-4",
        excerpt=text,
        metadata={"retrieval_tool": "read_only_file_search", "source_type": "document"},
    )


def calculation_check(goal: str, answer: str, cited: list[EvidenceReference], found: list[EvidenceReference] = ()):
    now = datetime.now(UTC)
    request = ToolRequest(tool_name="calculator", arguments={"expression": "1"})
    result = RuleBasedEvaluator().evaluate(
        run_id=uuid4(),
        request=AgentRequest(goal=goal),
        plan=TaskPlan(goal=goal, steps=[TaskStep(description="Calculate", status=StepStatus.COMPLETED)]),
        answer=answer,
        evidence=[*cited, *found],
        citations=[Citation(evidence_id=item.evidence_id) for item in cited],
        tool_requests=[request],
        tool_results=[
            ToolResult(
                request_id=request.request_id,
                tool_name="calculator",
                success=True,
                output={},
                started_at=now,
                completed_at=now,
                duration_ms=0,
            )
        ],
        permission_decisions=[
            PermissionDecision(
                request_id=request.request_id, tool_name="calculator", allowed=True, reason="ok", decided_at=now
            )
        ],
        unsupported_claims=[],
    )
    return next(check for check in result.rule_based_checks if check.name == "calculator_evidence_consistency")


DUCKS = "I had 4 ducks and two of the ducks were eaten by an alligator. One duck drowned. How many ducks were left?"


class CalculatedAnswerTests(unittest.TestCase):
    def test_a_result_the_calculation_did_not_give_fails_even_when_its_value_appears(self) -> None:
        textbook = passage("It takes five half-lives: 20,000 dpm drops to 10,000 dpm after 1 half-life.")
        check = calculation_check(
            DUCKS,
            "Starting with 4 ducks, subtracting the 2 eaten by an alligator and the 1 that drowned "
            "results in 0 remaining ducks.",
            [computed("4 - 2 - 1", 1)],
            found=[textbook],  # retrieved but not cited: its numbers support nothing
        )
        self.assertFalse(check.passed)
        self.assertIn("states 0", check.details)

    def test_the_calculated_result_passes(self) -> None:
        check = calculation_check(DUCKS, "4 - 2 - 1 = 1, so 1 duck was left.", [computed("4 - 2 - 1", 1)])
        self.assertTrue(check.passed, check.details)

    def test_a_wrong_result_built_from_the_calculations_own_operands_fails(self) -> None:
        check = calculation_check(DUCKS, "With the 1 that drowned, 3 ducks were left.", [computed("4 - 2 - 1", 1)])
        self.assertFalse(check.passed)
        self.assertIn("states 3", check.details)

    def test_one_step_on_checked_values_passes(self) -> None:
        brakes = computed("sum of Qty where Category is Brakes", 477, tool="table_calculate")
        accessories = computed("sum of Qty where Category is Accessories", 383, tool="table_calculate")
        check = calculation_check(
            "How many units are in Brakes and Accessories combined?",
            "Brakes hold 477 units and Accessories 383, 860 units combined.",
            [brakes, accessories],
        )
        self.assertTrue(check.passed, check.details)

        stock = computed("38 + 16", 54)
        minimum = passage("The new Q2 safety stock minimum is thirty-two units.")
        check = calculation_check(
            "By how many units does the stock exceed the safety minimum?",
            "Stock of 54 units exceeds the minimum of 32 units by 22 units.",
            [stock, minimum],
        )
        self.assertTrue(check.passed, check.details)

    def test_leaving_the_citation_out_does_not_skip_the_check(self) -> None:
        now = datetime.now(UTC)
        calculation = computed("4 - 2 - 1", 1)

        def grade(answer: str):
            result = RuleBasedEvaluator().evaluate(
                run_id=uuid4(),
                request=AgentRequest(goal=DUCKS),
                plan=TaskPlan(goal=DUCKS, steps=[TaskStep(description="Calculate", status=StepStatus.COMPLETED)]),
                answer=answer,
                evidence=[calculation],
                citations=[],
                tool_requests=[],
                tool_results=[],
                permission_decisions=[],
                unsupported_claims=[],
            )
            return next(c for c in result.rule_based_checks if c.name == "calculator_evidence_consistency")

        self.assertFalse(grade("0 ducks were left.").passed)
        self.assertTrue(grade("1 duck was left.").passed)
        self.assertTrue(grade("The question cannot be answered from what was found.").passed)


if __name__ == "__main__":
    unittest.main()
