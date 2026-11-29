from __future__ import annotations

import unittest
from datetime import UTC, datetime

from agi_agent_runtime.evidence import build_evidence_bundle
from agi_contracts import ToolRequest, ToolResult


class EvidenceBundleTests(unittest.TestCase):
    def test_host_ids_hashes_and_change_detection(self) -> None:
        request = ToolRequest(
            tool_name="read_only_file_search", arguments={"query": "Orion"}
        )
        first = build_evidence_bundle([request], [_result(request, "Fact one")])
        repeated = build_evidence_bundle([request], [_result(request, "Fact one")])
        changed = build_evidence_bundle([request], [_result(request, "Fact two")])
        self.assertEqual(first.items[0].source_hash, repeated.items[0].source_hash)
        # The same passage keeps its id across rebuilds, so citations made before a later
        # search still resolve; different content gets a different id.
        self.assertEqual(first.items[0].evidence_id, repeated.items[0].evidence_id)
        self.assertNotEqual(first.items[0].evidence_id, changed.items[0].evidence_id)
        self.assertEqual(first.bundle_hash, repeated.bundle_hash)
        self.assertNotEqual(first.bundle_hash, changed.bundle_hash)

    def test_calculator_result_becomes_tool_evidence(self) -> None:
        request = ToolRequest(
            tool_name="calculator", arguments={"expression": "37 * 14"}
        )
        now = datetime.now(UTC)
        bundle = build_evidence_bundle(
            [request],
            [
                ToolResult(
                    request_id=request.request_id,
                    tool_name=request.tool_name,
                    success=True,
                    output={"expression": "37 * 14", "value": 518},
                    started_at=now,
                    completed_at=now,
                    duration_ms=0,
                )
            ],
        )

        self.assertEqual(bundle.evidence_count, 1)
        self.assertEqual(bundle.items[0].source_id, "tool:calculator")
        self.assertEqual(bundle.items[0].source_type, "tool_result")
        self.assertEqual(bundle.items[0].excerpt, "37 * 14 = 518")

    def test_table_calculation_becomes_computed_evidence(self) -> None:
        request = ToolRequest(
            tool_name="table_calculate",
            arguments={"root_label": "documents1", "relative_path": "stock.xlsx", "operation": "sum"},
        )
        now = datetime.now(UTC)
        bundle = build_evidence_bundle(
            [request],
            [
                ToolResult(
                    request_id=request.request_id,
                    tool_name=request.tool_name,
                    success=True,
                    output={
                        "relative_path": "stock.xlsx",
                        "content_sha256": "d" * 64,
                        "value": 47,
                        "location": "sheet Items, rows 4-7",
                        "summary": "Sum of Qty over 4 rows in sheet Items = 47 (rows 4, 5, 6, 7)",
                    },
                    started_at=now,
                    completed_at=now,
                    duration_ms=0,
                )
            ],
        )

        item = bundle.items[0]
        self.assertEqual(item.source_id, "tool:table_calculate")
        self.assertEqual(item.source_type, "tool_result")
        self.assertEqual(item.metadata["value"], 47)
        self.assertEqual(item.metadata["location"], "sheet Items, rows 4-7")
        self.assertTrue(item.excerpt.startswith("From stock.xlsx: Sum of Qty"))

    def test_any_file_name_gives_a_valid_source_id(self) -> None:
        from agi_agent_runtime.evidence import safe_source_id

        request = ToolRequest(tool_name="read_only_file_search", arguments={"query": "yes"})
        result = _result(request, "Must answer YES or NO.")
        match = result.output["matches"][0]
        match["source_id"] = "documents1:MINIMUM QUALIFICATIONS (Q-04DY).xlsx"
        match["relative_path"] = "MINIMUM QUALIFICATIONS (Q-04DY).xlsx"

        item = build_evidence_bundle([request], [result]).items[0]

        self.assertRegex(item.source_id, r"^documents1:MINIMUM_QUALIFICATIONS__Q-04DY_.xlsx-[0-9a-f]{10}$")
        self.assertEqual(item.metadata["relative_path"], "MINIMUM QUALIFICATIONS (Q-04DY).xlsx")
        # Nested folders, long names, and names differing only in unsafe characters.
        self.assertNotEqual(safe_source_id("d:a b.txt"), safe_source_id("d:a_b.txt"))
        self.assertLessEqual(len(safe_source_id("d:" + "x" * 300)), 128)
        self.assertEqual(safe_source_id("documents1:notes.md"), "documents1:notes.md")
        self.assertTrue(safe_source_id("d:reports/q3.txt").startswith("d:reports_q3.txt-"))

    def test_search_location_is_kept_for_citation(self) -> None:
        request = ToolRequest(tool_name="read_only_file_search", arguments={"query": "hydrogen"})
        result = _result(request, "A hydrogen bond is about 10% as strong.")
        result.output["matches"][0]["location"] = "page 355"

        bundle = build_evidence_bundle([request], [result])

        self.assertEqual(bundle.items[0].metadata["location"], "page 355")

    def test_reader_lines_follow_the_page_and_row_markers(self) -> None:
        request = ToolRequest(
            tool_name="read_only_file_reader",
            arguments={"root_label": "documents1", "relative_path": "book.pdf"},
        )
        now = datetime.now(UTC)
        bundle = build_evidence_bundle(
            [request],
            [
                ToolResult(
                    request_id=request.request_id,
                    tool_name=request.tool_name,
                    success=True,
                    output={
                        "source_id": "documents1:book.pdf",
                        "relative_path": "book.pdf",
                        "content_sha256": "b" * 64,
                        "line_start": 40,
                        "line_end": 44,
                        "content": "end of a page\n\n[Page 12]\nnext page text\n## Sheet: Items\n",
                        "total_lines": 90,
                        "truncated": True,
                        "start_location": "page 11",
                    },
                    started_at=now,
                    completed_at=now,
                    duration_ms=0,
                )
            ],
        )

        locations = {item.excerpt: item.metadata.get("location") for item in bundle.items}
        self.assertEqual(locations["end of a page"], "page 11")
        self.assertEqual(locations["next page text"], "page 12")

    def test_reader_rows_of_a_sheet(self) -> None:
        request = ToolRequest(
            tool_name="read_only_file_reader",
            arguments={"root_label": "documents1", "relative_path": "stock.xlsx"},
        )
        now = datetime.now(UTC)
        bundle = build_evidence_bundle(
            [request],
            [
                ToolResult(
                    request_id=request.request_id,
                    tool_name=request.tool_name,
                    success=True,
                    output={
                        "source_id": "documents1:stock.xlsx",
                        "relative_path": "stock.xlsx",
                        "content_sha256": "c" * 64,
                        "line_start": 1,
                        "line_end": 3,
                        "content": "## Sheet: Items\nColumns: Code | Qty\nRow 7 | Code: K-1 | Qty: 4",
                        "total_lines": 3,
                        "truncated": False,
                        "start_location": "sheet Items",
                    },
                    started_at=now,
                    completed_at=now,
                    duration_ms=0,
                )
            ],
        )

        locations = {item.excerpt: item.metadata.get("location") for item in bundle.items}
        self.assertEqual(locations["Row 7 | Code: K-1 | Qty: 4"], "sheet Items, row 7")
        self.assertEqual(locations["Columns: Code | Qty"], "sheet Items")


def _result(request: ToolRequest, snippet: str) -> ToolResult:
    now = datetime.now(UTC)
    return ToolResult(
        request_id=request.request_id,
        tool_name=request.tool_name,
        success=True,
        output={
            "matches": [
                {
                    "source_id": "documents:orion.md",
                    "relative_path": "orion.md",
                    "content_sha256": "a" * 64,
                    "line_start": 1,
                    "line_end": 1,
                    "snippet": snippet,
                }
            ]
        },
        started_at=now,
        completed_at=now,
        duration_ms=0,
    )


if __name__ == "__main__":
    unittest.main()
