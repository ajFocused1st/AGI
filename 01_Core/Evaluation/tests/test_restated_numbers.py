"""A cited figure restated in a larger unit is supported; nothing looser is."""

from __future__ import annotations

import re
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

GOAL = "What was PepsiCo's FY2021 capital expenditure in USD billions?"
STATEMENT = EvidenceReference(
    source_id="documents1:PEPSICO_2021_10K.pdf",
    source_path="PEPSICO_2021_10K.pdf",
    locator="page 63",
    excerpt="Consolidated Statement of Cash Flows PepsiCo, Inc. Investing Activities Capital spending (4,625) (4,240)",
    metadata={"retrieval_tool": "read_only_file_search", "source_type": "document"},
)


def uncited(answer: str) -> str:
    """The numbers the support check calls uncited ("" when none)."""
    found = re.search(r"uncited dates or numbers: ([^;]*)", support(answer).details or "")
    return found.group(1) if found else ""


def support(answer: str):
    now = datetime.now(UTC)
    request = ToolRequest(tool_name="read_only_file_search", arguments={"query": "capital spending"})
    result = RuleBasedEvaluator().evaluate(
        run_id=uuid4(),
        request=AgentRequest(goal=GOAL),
        plan=TaskPlan(goal=GOAL, steps=[TaskStep(description="Search", status=StepStatus.COMPLETED)]),
        answer=answer,
        evidence=[STATEMENT],
        citations=[Citation(evidence_id=STATEMENT.evidence_id)],
        tool_requests=[request],
        tool_results=[
            ToolResult(
                request_id=request.request_id, tool_name="read_only_file_search", success=True,
                output={}, started_at=now, completed_at=now, duration_ms=0,
            )
        ],
        permission_decisions=[
            PermissionDecision(
                request_id=request.request_id, tool_name="read_only_file_search", allowed=True,
                reason="allowed", decided_at=now,
            )
        ],
        unsupported_claims=[],
    )
    return next(check for check in result.rule_based_checks if check.name == "document_evidence_support")


CITE = " [PEPSICO_2021_10K.pdf (page 63)]"


class RestatedNumberTests(unittest.TestCase):
    def test_a_cited_figure_restated_in_billions_is_supported(self) -> None:
        self.assertEqual(uncited(f"Capital spending was $4,625 million, about $4.6 billion.{CITE}"), "")
        self.assertEqual(uncited(f"Capital spending was $4,625 million ($4.63 billion).{CITE}"), "")

    def test_a_wrong_rounding_is_not(self) -> None:
        self.assertEqual(uncited(f"Capital spending was $4,625 million, about $4.7 billion.{CITE}"), "4.7")

    def test_a_restatement_needs_both_units_written(self) -> None:
        # No unit on the cited figure: the answer never says what 4.6 restates.
        self.assertEqual(uncited(f"Capital spending was 4,625, about $4.6 billion.{CITE}"), "4.6")
        # No unit on the restated figure.
        self.assertEqual(uncited(f"Capital spending was $4,625 million, about 4.6 in all.{CITE}"), "4.6")

    def test_a_figure_not_cited_cannot_be_restated(self) -> None:
        self.assertEqual(uncited(f"Capital spending was $5,125 million, about $5.1 billion.{CITE}"), "5.1, 5125")

    def test_only_into_a_larger_unit(self) -> None:
        self.assertEqual(
            uncited(f"Capital spending was $4,625 million, or $4,625,000 thousand.{CITE}"), "4625000"
        )


if __name__ == "__main__":
    unittest.main()
