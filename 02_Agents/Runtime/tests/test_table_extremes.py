"""Highest, lowest and average over table rows come from table_calculate, not a few passages."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agi_agent_runtime import AgentRuntime, AtomicJsonRunStore
from agi_contracts import AgentProfile, AgentRequest, RunRecord, TaskRequirements
from agi_evaluation import RuleBasedEvaluator
from agi_ollama import ScriptedModelAdapter, ScriptedReply
from agi_tools import (
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    SearchRoot,
    TableCalculate,
    ToolRegistry,
)

SEARCH = "read_only_file_search"
READER = "read_only_file_reader"
TABLE = "table_calculate"
ROWS = "\n".join(f"T-{index},Region {index % 4},{1000 + index * 37}" for index in range(1, 60))


def reply(payload: dict) -> ScriptedReply:
    return ScriptedReply(content="", structured_output=payload)


def plan(*calls: dict) -> ScriptedReply:
    return reply({"steps": [{"description": "Research"}], "tool_calls": list(calls)})


class TableExtremeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._documents = tempfile.TemporaryDirectory()
        self._logs = tempfile.TemporaryDirectory()
        root = Path(self._documents.name)
        (root / "tanks.csv").write_text(f"Tank Code,Region,Capacity Litres\n{ROWS}\n", encoding="utf-8")
        roots = (SearchRoot(label="documents1", path=root),)
        reader = ReadOnlyFileReader(ReadOnlyFileReaderConfig(roots=roots))
        self.registry = ToolRegistry()
        self.registry.register(ReadOnlyFileSearch(ReadOnlyFileSearchConfig(roots=roots)))
        self.registry.register(reader)
        self.registry.register(TableCalculate(reader))
        self.profile = AgentProfile(
            id="researcher",
            description="table probe",
            model="scripted",
            allowed_tools=[SEARCH, READER, TABLE],
            permissions=["filesystem.search.readonly", "filesystem.read.readonly"],
            allowed_document_roots=[str(root)],
            max_steps=4,
            max_tool_calls=6,
        )

    def tearDown(self) -> None:
        self._documents.cleanup()
        self._logs.cleanup()

    async def run_case(self, replies: list[ScriptedReply], goal: str):
        adapter = ScriptedModelAdapter(replies)
        runtime = AgentRuntime(
            model_adapter=adapter,
            tool_executor=self.registry,
            evaluator=RuleBasedEvaluator(),
            run_store=AtomicJsonRunStore(Path(self._logs.name) / "logs"),
            enable_model_critique=False,
        )
        response = await runtime.run(
            AgentRequest(goal=goal, agent_profile_id="researcher"),
            self.profile,
            requirements=TaskRequirements(required_capabilities=[SEARCH], requires_grounding=True),
        )
        record = RunRecord.model_validate_json(
            (Path(self._logs.name) / "logs" / str(response.run_id) / "run.json").read_text(encoding="utf-8")
        )
        return record, [request.metadata["phase"] for request in adapter.requests]

    async def test_a_highest_value_question_gets_table_maths(self) -> None:
        record, phases = await self.run_case(
            [
                plan({"tool_name": SEARCH, "arguments": {"query": "tank capacity litres"}}),
                reply(
                    {
                        "tool_calls": [
                            {
                                "tool_name": TABLE,
                                "arguments": {
                                    "root_label": "documents1",
                                    "relative_path": "tanks.csv",
                                    "operation": "max",
                                    "column": "Capacity Litres",
                                },
                            }
                        ]
                    }
                ),
                reply({"answer": "The highest tank capacity is 3183 litres (tank T-59)."}),
            ],
            "Which tank has the highest capacity in litres?",
        )
        self.assertEqual(phases, ["plan", "observe", "answer"])
        table_results = [result for result in record.tool_results if result.tool_name == TABLE]
        self.assertTrue(table_results and table_results[0].success)
        self.assertEqual(table_results[0].output["value"], 3183)

    async def test_how_many_items_is_counted_not_summed(self) -> None:
        record, phases = await self.run_case(
            [
                plan({"tool_name": SEARCH, "arguments": {"query": "Region 1 tanks"}}),
                reply(
                    {
                        "tool_calls": [
                            {
                                "tool_name": TABLE,
                                "arguments": {
                                    "root_label": "documents1",
                                    "relative_path": "tanks.csv",
                                    "operation": "count",
                                    "column": "Tank Code",
                                    "where": {"Region": ["Region 1"]},
                                },
                            }
                        ]
                    }
                ),
                reply({"answer": "There are 15 tank items in Region 1."}),
            ],
            "How many tank items are in Region 1?",
        )
        self.assertEqual(phases, ["plan", "observe", "answer"])
        table = next(result for result in record.tool_results if result.tool_name == TABLE)
        self.assertEqual(table.output["value"], 15)

    async def test_how_many_units_needs_no_count(self) -> None:
        _, phases = await self.run_case(
            [
                plan({"tool_name": SEARCH, "arguments": {"query": "T-12 capacity"}}),
                reply({"answer": "Tank T-12 holds 1444 litres."}),
            ],
            "How many litre units does tank T-12 hold?",
        )
        self.assertEqual(phases, ["plan", "answer"])

    async def test_a_single_row_lookup_needs_no_extra_step(self) -> None:
        _, phases = await self.run_case(
            [
                plan({"tool_name": SEARCH, "arguments": {"query": "T-12 capacity"}}),
                reply({"answer": "Tank T-12 holds 1444 litres."}),
            ],
            "What is the capacity of tank T-12?",
        )
        self.assertEqual(phases, ["plan", "answer"])


if __name__ == "__main__":
    unittest.main()
