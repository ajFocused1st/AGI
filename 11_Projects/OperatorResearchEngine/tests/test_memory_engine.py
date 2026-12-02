"""Verified findings: a passed answer's cited passages are remembered and recalled later."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from agi_agent_runtime import AgentRuntime, AtomicJsonRunStore
from agi_contracts import AgentProfile, ModelRequest, ModelResponse, ModelUsage, RunRecord
from agi_evaluation import RuleBasedEvaluator
from agi_memory import FindingStore, MemoryRecall, MemoryRecallConfig
from agi_tools import (
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    SearchRoot,
    ToolRegistry,
)
from operator_research_engine.runtime import OperatorResearchEngine, remembered_passages

SEARCH = "read_only_file_search"
TANKS = "# Tank Register\n\n[T1] The North tank holds 4500 litres of water.\n\n[T2] The South tank holds 2200 litres.\n"


class CitingModel:
    """Plans a search, then answers from the passage about the North tank, citing it."""

    def __init__(self, keyword: str = "North tank", answer: str = "The North tank holds 4500 litres of water.") -> None:
        self.phases: list[str] = []
        self.keyword = keyword
        self.answer = answer

    async def generate(self, request: ModelRequest) -> ModelResponse:
        phase = str(request.metadata["phase"])
        self.phases.append(phase)
        if phase == "plan":
            structured: dict = {
                "steps": [{"description": "Search the tank register"}],
                "tool_calls": [{"tool_name": SEARCH, "arguments": {"query": "North tank litres"}}],
            }
        elif phase.startswith("answer"):
            payload = json.loads(request.messages[-1].content)
            north = next(item for item in payload["evidence"] if self.keyword in item["excerpt"])
            structured = {
                "answer": self.answer,
                "claims": [{"text": self.answer, "evidence_ids": [north["evidence_id"]]}],
                "cited_evidence_ids": [north["evidence_id"]],
            }
        else:
            structured = {"tool_calls": []}
        return ModelResponse(
            request_id=request.request_id,
            model=request.model,
            content="",
            structured_output=structured,
            usage=ModelUsage(input_tokens=10, output_tokens=10),
        )


class MemoryEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        base = Path(self._folder.name)
        self.documents = base / "documents"
        self.documents.mkdir()
        (self.documents / "tanks.md").write_text(TANKS, encoding="utf-8", newline="\n")
        self.logs = base / "logs"
        self.store = FindingStore(base / "memory" / "findings.sqlite3")

    def tearDown(self) -> None:
        self._folder.cleanup()

    def engine(self, model: CitingModel | None = None) -> tuple[OperatorResearchEngine, CitingModel]:
        roots = (SearchRoot(label="documents1", path=self.documents),)
        registry = ToolRegistry()
        registry.register(ReadOnlyFileSearch(ReadOnlyFileSearchConfig(roots=roots)))
        registry.register(ReadOnlyFileReader(ReadOnlyFileReaderConfig(roots=roots)))
        registry.register(MemoryRecall(self.store, MemoryRecallConfig(roots={"documents1": self.documents})))
        model = model or CitingModel()
        runtime = AgentRuntime(
            model_adapter=model,
            tool_executor=registry,
            evaluator=RuleBasedEvaluator(),
            run_store=AtomicJsonRunStore(self.logs),
            enable_model_critique=False,
            tool_call_limits={"memory_recall": 1},
        )
        profile = AgentProfile(
            id="researcher",
            description="memory probe",
            model="scripted",
            allowed_tools=[SEARCH, "read_only_file_reader", "memory_recall"],
            permissions=["filesystem.search.readonly", "filesystem.read.readonly", "memory.read"],
            allowed_document_roots=[str(self.documents)],
            max_steps=4,
            max_tool_calls=6,
        )
        return OperatorResearchEngine(runtime=runtime, profile=profile, memory=self.store), model

    def ask(self, question: str):
        engine, model = self.engine()
        response = asyncio.run(engine.research(question))
        record = RunRecord.model_validate_json((self.logs / str(response.run_id) / "run.json").read_text(encoding="utf-8"))
        return response, record

    def recalled(self, record: RunRecord) -> list:
        return [item for item in record.evidence_bundle.items if item.retrieval_tool == "memory_recall"]

    def test_a_passed_answer_is_remembered_and_recalled_for_a_similar_question(self) -> None:
        first, record = self.ask("How many litres does the North tank hold?")
        self.assertEqual(first.evaluation.verdict.value, "passed")
        self.assertEqual(self.recalled(record), [])  # nothing remembered yet
        self.assertEqual(self.store.count(), 1)

        second, record = self.ask("What is the capacity in litres of the North tank?")
        recalled = self.recalled(record)
        self.assertEqual(len(recalled), 1)
        self.assertEqual(recalled[0].source_type, "document")
        self.assertIn("North tank holds 4500 litres", recalled[0].excerpt)
        self.assertIn({"action": "host_memory_recall", "tool_name": "memory_recall"}, record.metadata["host_actions"])
        self.assertEqual(second.evaluation.verdict.value, "passed")

    def test_a_changed_file_is_not_recalled(self) -> None:
        self.ask("How many litres does the North tank hold?")
        (self.documents / "tanks.md").write_text(TANKS.replace("4500", "4800"), encoding="utf-8", newline="\n")
        _, record = self.ask("How many litres does the North tank hold?")
        self.assertEqual(self.recalled(record), [])
        memory_result = next(result for result in record.tool_results if result.tool_name == "memory_recall")
        self.assertEqual(memory_result.output["dropped_changed_files"], 1)

    def test_a_taught_fact_is_cited_as_its_own_source_and_not_copied_into_findings(self) -> None:
        engine, _ = self.engine()
        fact = engine.teach("The South tank is painted green.")
        model = CitingModel(keyword="painted green", answer="The South tank is painted green.")
        engine, _ = self.engine(model)
        response = asyncio.run(engine.research("What colour is the South tank painted?"))

        self.assertEqual(response.evaluation.verdict.value, "passed")
        cited = {citation.evidence_id for citation in response.citations}
        sources = [item.source_path for item in response.evidence if item.evidence_id in cited]
        self.assertEqual(sources, [f"Taught by you (fact {fact.fact_id})"])
        self.assertEqual(remembered_passages(response), [])  # facts live only in the facts list
        self.assertTrue(engine.forget_fact(fact.fact_id))
        self.assertEqual(engine.facts(), [])

    def test_only_cited_document_and_web_passages_are_kept(self) -> None:
        response, _ = self.ask("How many litres does the North tank hold?")
        cited = {citation.evidence_id for citation in response.citations}
        passages = remembered_passages(response)
        self.assertEqual(len(passages), len(cited))
        self.assertTrue(all(item.source_type == "document" for item in passages))
        self.assertTrue(all(item.retrieval_tool == SEARCH for item in passages))
        self.assertIn("North tank", passages[0].excerpt)


if __name__ == "__main__":
    unittest.main()
