"""Web search: a backup when the documents do not answer, or on the question's request."""

from __future__ import annotations

import tempfile
import unittest
from urllib.parse import unquote_plus
from pathlib import Path

from agi_agent_runtime import AgentRuntime, AtomicJsonRunStore
from agi_contracts import AgentProfile, AgentRequest, RunRecord, TaskRequirements
from agi_evaluation import RuleBasedEvaluator
from agi_ollama import ScriptedModelAdapter, ScriptedReply
from agi_tools import (
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    SearchRoot,
    ToolRegistry,
    WebSearch,
    WebSearchConfig,
)

SEARCH = "read_only_file_search"
WEB = "web_search"
GOAL = "How long is the Kestrel pump warranty?"
UNSURE = "The available evidence does not state the Kestrel pump warranty."


def reply(payload: dict) -> ScriptedReply:
    return ScriptedReply(content="", structured_output=payload)


def plan(*calls: dict) -> ScriptedReply:
    return reply({"steps": [{"description": "Research"}], "tool_calls": list(calls)})


class WebFallbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._documents = tempfile.TemporaryDirectory()
        self._logs = tempfile.TemporaryDirectory()
        root = Path(self._documents.name)
        (root / "kestrel.md").write_text(
            "# Kestrel Pump\n\n[K1] Kestrel moves 40 litres per minute.\n", encoding="utf-8"
        )
        self.root = root
        self.web_queries: list[str] = []
        self.web_description = "Every Kestrel pump carries a five-year warranty."

        def transport(url: str, headers: dict[str, str], timeout: float) -> dict[str, object]:
            self.web_queries.append(url)
            return {
                "web": {
                    "results": [
                        {
                            "title": "Kestrel Pump warranty terms",
                            "url": "https://pumps.example.com/kestrel/warranty",
                            "description": self.web_description,
                        }
                    ]
                }
            }

        roots = (SearchRoot(label="documents1", path=root),)
        self.registry = ToolRegistry()
        self.registry.register(ReadOnlyFileSearch(ReadOnlyFileSearchConfig(roots=roots)))
        self.registry.register(WebSearch(WebSearchConfig(api_key="test-key"), transport=transport))
        self.profile = AgentProfile(
            id="researcher",
            description="web probe",
            model="scripted",
            allowed_tools=[SEARCH, WEB],
            permissions=["filesystem.search.readonly", "network.web_search"],
            allowed_document_roots=[str(root)],
            max_steps=4,
            max_tool_calls=6,
        )
        self.requirements = TaskRequirements(required_capabilities=[SEARCH], requires_grounding=True)

    def tearDown(self) -> None:
        self._documents.cleanup()
        self._logs.cleanup()

    async def run_case(self, replies: list[ScriptedReply], goal: str = GOAL, **runtime_options):
        adapter = ScriptedModelAdapter(replies)
        runtime = AgentRuntime(
            model_adapter=adapter,
            tool_executor=self.registry,
            evaluator=RuleBasedEvaluator(),
            run_store=AtomicJsonRunStore(Path(self._logs.name) / "logs"),
            enable_model_critique=False,
            **runtime_options,
        )
        response = await runtime.run(
            AgentRequest(goal=goal, agent_profile_id="researcher"),
            self.profile,
            requirements=self.requirements,
        )
        record = RunRecord.model_validate_json(
            (Path(self._logs.name) / "logs" / str(response.run_id) / "run.json").read_text(encoding="utf-8")
        )
        return record, [request.metadata["phase"] for request in adapter.requests]

    def tools_used(self, record: RunRecord) -> list[str]:
        return [request.tool_name for request in record.tool_requests]

    async def test_the_web_is_searched_when_the_documents_leave_the_answer_unsure(self) -> None:
        record, phases = await self.run_case(
            [
                plan({"tool_name": SEARCH, "arguments": {"query": "Kestrel warranty"}}),
                reply({"uncertainty": UNSURE}),
                reply({"tool_calls": []}),
                reply({"answer": "Every Kestrel pump carries a five-year warranty."}),
            ]
        )
        self.assertEqual(phases, ["plan", "answer", "observe", "answer_web"])
        self.assertEqual(self.tools_used(record).count(WEB), 1)
        web_items = [item for item in record.evidence_bundle.items if item.source_type == "web"]
        self.assertEqual(len(web_items), 1)
        self.assertEqual(web_items[0].metadata["url"], "https://pumps.example.com/kestrel/warranty")
        self.assertIn("five-year warranty", record.response.answer)
        self.assertIn({"action": "host_web_fallback", "tool_name": WEB}, record.metadata["host_actions"])

    async def test_an_unreadable_answer_is_corrected_from_the_documents_not_the_web(self) -> None:
        record, phases = await self.run_case(
            [
                plan({"tool_name": SEARCH, "arguments": {"query": "Kestrel flow rate"}}),
                ScriptedReply(content="Kestrel moves... {not json"),
                reply({"answer": "Kestrel moves 40 litres per minute."}),
            ],
            goal="What is the Kestrel pump flow rate?",
        )
        self.assertEqual(phases[:2], ["plan", "answer"])
        self.assertNotIn("answer_web", phases)
        self.assertEqual(self.web_queries, [])
        self.assertIn("40 litres", record.response.answer)

    async def test_no_web_search_when_the_documents_answer(self) -> None:
        record, phases = await self.run_case(
            [
                plan({"tool_name": SEARCH, "arguments": {"query": "Kestrel flow rate"}}),
                reply({"answer": "Kestrel moves 40 litres per minute."}),
            ],
            goal="What is the Kestrel pump flow rate?",
        )
        self.assertEqual(phases, ["plan", "answer"])
        self.assertNotIn(WEB, self.tools_used(record))
        self.assertEqual(self.web_queries, [])

    async def test_a_question_asking_for_the_web_gets_a_web_search_at_once(self) -> None:
        goal = "Search the web for the Kestrel pump warranty."
        record, phases = await self.run_case(
            [
                plan({"tool_name": SEARCH, "arguments": {"query": "Kestrel warranty"}}),
                reply({"answer": "Every Kestrel pump carries a five-year warranty."}),
            ],
            goal=goal,
        )
        self.assertEqual(phases, ["plan", "answer"])
        self.assertEqual(self.tools_used(record).count(WEB), 1)
        self.assertIn({"action": "host_web_request", "tool_name": WEB}, record.metadata["host_actions"])

    async def test_web_calls_past_the_per_question_limit_are_skipped(self) -> None:
        record, _ = await self.run_case(
            [
                plan(
                    {"tool_name": SEARCH, "arguments": {"query": "Kestrel warranty"}},
                    {"tool_name": WEB, "arguments": {"query": "Kestrel pump warranty"}},
                    {"tool_name": WEB, "arguments": {"query": "Kestrel guarantee years"}},
                ),
                reply({"answer": "Every Kestrel pump carries a five-year warranty."}),
            ],
            tool_call_limits={WEB: 1},
        )
        self.assertEqual(self.tools_used(record).count(WEB), 1)
        self.assertEqual(len(self.web_queries), 1)
        self.assertIn("tool_call_limit_reached", [error.code for error in record.errors])

    async def test_no_web_search_when_the_profile_does_not_allow_it(self) -> None:
        self.profile = self.profile.model_copy(
            update={"allowed_tools": [SEARCH], "permissions": ["filesystem.search.readonly"]}
        )
        record, phases = await self.run_case(
            [
                plan({"tool_name": SEARCH, "arguments": {"query": "Kestrel warranty"}}),
                reply({"uncertainty": UNSURE}),
                reply({"tool_calls": []}),
            ]
        )
        self.assertEqual(phases, ["plan", "answer", "observe"])
        self.assertNotIn(WEB, self.tools_used(record))
        self.assertEqual(self.web_queries, [])

    async def test_a_web_part_that_points_back_is_searched_with_the_documents_answer(self) -> None:
        self.web_description = "Mara Lindqvist founded Fjord Hydraulics in Bergen."
        (self.root / "design.md").write_text(
            "# Design\n\n[D1] The Kestrel pump was designed by Mara K. Lindqvist.\n", encoding="utf-8"
        )
        goal = "Who designed the Kestrel pump? Then search the web for that designer's company."
        record, phases = await self.run_case(
            [
                plan({"tool_name": SEARCH, "arguments": {"query": "Kestrel pump designer"}}),
                reply({"answer": "The Kestrel pump was designed by Mara K. Lindqvist."}),
                reply({"answer": "The Kestrel pump was designed by Mara K. Lindqvist, who founded Fjord Hydraulics."}),
            ],
            goal=goal,
        )
        self.assertEqual(phases, ["plan", "answer", "answer_web"])
        self.assertEqual(len(self.web_queries), 1)
        sent = unquote_plus(self.web_queries[0])
        # The name the documents gave, plus the web part's own words; nothing else from them.
        self.assertIn("Mara K. Lindqvist", sent)
        self.assertIn("company", sent)
        self.assertNotIn("litres", sent)
        self.assertNotIn("that designer", sent)
        self.assertIn({"action": "host_web_chained", "tool_name": WEB}, record.metadata["host_actions"])
        self.assertIn("Fjord Hydraulics", record.response.answer)

    def test_the_web_part_leaves_out_the_calculation_that_follows_it(self) -> None:
        from agi_agent_runtime.runtime import chained_web_part

        self.assertEqual(
            chained_web_part(
                "Who designed the Kestrel pump? Then search the web for the year that designer "
                "was born, and calculate how old they were in 2020."
            ),
            "the year that designer was born",
        )

    async def test_a_web_search_the_model_plans_early_waits_for_the_name(self) -> None:
        self.web_description = "Mara Lindqvist founded Fjord Hydraulics in Bergen."
        (self.root / "design.md").write_text(
            "# Design\n\n[D1] The Kestrel pump was designed by Mara K. Lindqvist.\n", encoding="utf-8"
        )
        goal = "Who designed the Kestrel pump? Then search the web for that designer's company."
        record, phases = await self.run_case(
            [
                plan(
                    {"tool_name": SEARCH, "arguments": {"query": "Kestrel pump designer"}},
                    {"tool_name": WEB, "arguments": {"query": "Kestrel pump designer company"}},
                ),
                reply({"answer": "The Kestrel pump was designed by Mara K. Lindqvist."}),
                reply({"answer": "The Kestrel pump was designed by Mara K. Lindqvist, who founded Fjord Hydraulics."}),
            ],
            goal=goal,
        )
        self.assertEqual(len(self.web_queries), 1)
        self.assertIn("Mara K. Lindqvist", unquote_plus(self.web_queries[0]))
        actions = [action["action"] for action in record.metadata["host_actions"]]
        self.assertIn("held_web_search_for_chain", actions)
        self.assertIn("host_web_chained", actions)


if __name__ == "__main__":
    unittest.main()
