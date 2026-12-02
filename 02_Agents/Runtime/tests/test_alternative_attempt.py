"""An answer that fails its checks gets one more route before passages are shown instead."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agi_agent_runtime import AgentRuntime, AtomicJsonRunStore
from agi_contracts import AgentProfile, AgentRequest, ModelRequest, ModelResponse, ModelUsage, RunRecord, TaskRequirements
from agi_evaluation import RuleBasedEvaluator
from agi_tools import (
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    SearchRoot,
    ToolRegistry,
)

SEARCH, READER = "read_only_file_search", "read_only_file_reader"
GOAL = "Who signed the harbour release statement?"
LINES = [f"Line {n}: routine harbour log entry." for n in range(1, 40)]
LINES[19] = "The harbour release statement was prepared in March."
LINES[21] = "It was signed by Tamsin Vale, the harbour registrar."


class StubbornModel:
    """Answers without citations until it is given the wider reading."""

    def __init__(self) -> None:
        self.phases: list[str] = []

    async def generate(self, request: ModelRequest) -> ModelResponse:
        phase = str(request.metadata["phase"])
        self.phases.append(phase)
        payload = json.loads(request.messages[-1].content)
        if phase == "plan":
            out: dict = {"steps": [{"description": "Search"}], "tool_calls": [
                {"tool_name": SEARCH, "arguments": {"query": "harbour release statement prepared"}}]}
        elif phase == "answer_alternative":
            line = next(item for item in payload["evidence"] if "Tamsin Vale" in item["excerpt"])
            out = {"answer": "Tamsin Vale signed it.", "claims": [
                {"text": "Tamsin Vale signed the harbour release statement.", "evidence_ids": [line["evidence_id"]]}],
                "cited_evidence_ids": [line["evidence_id"]]}
        elif phase.startswith("answer"):
            out = {"answer": "Someone from the port office signed it."}  # uncited: fails its checks
        else:
            out = {"tool_calls": []}
        return ModelResponse(request_id=request.request_id, model=request.model, content="",
                             structured_output=out, usage=ModelUsage(input_tokens=10, output_tokens=10))


class AlternativeAttemptTests(unittest.IsolatedAsyncioTestCase):
    async def run_goal(self, try_alternatives: bool) -> tuple[RunRecord, StubbornModel]:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "documents"
            root.mkdir()
            (root / "log.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
            roots = (SearchRoot(label="documents1", path=root),)
            registry = ToolRegistry()
            registry.register(ReadOnlyFileSearch(ReadOnlyFileSearchConfig(roots=roots)))
            registry.register(ReadOnlyFileReader(ReadOnlyFileReaderConfig(roots=roots)))
            model = StubbornModel()
            runtime = AgentRuntime(
                model_adapter=model, tool_executor=registry, evaluator=RuleBasedEvaluator(),
                run_store=AtomicJsonRunStore(Path(folder) / "logs"), enable_model_critique=False,
                try_alternatives=try_alternatives,
            )
            profile = AgentProfile(
                id="researcher", description="alternative probe", model="scripted",
                allowed_tools=[SEARCH, READER], permissions=["filesystem.search.readonly", "filesystem.read.readonly"],
                allowed_document_roots=[str(root)], max_steps=6, max_tool_calls=8,
            )
            requirements = TaskRequirements(
                required_capabilities=[SEARCH], requires_grounding=True, requires_citations=True, minimum_citation_count=1
            )
            response = await runtime.run(AgentRequest(goal=GOAL, agent_profile_id="researcher"), profile, requirements=requirements)
            record = RunRecord.model_validate_json(
                (Path(folder) / "logs" / str(response.run_id) / "run.json").read_text(encoding="utf-8")
            )
        return record, model

    async def test_a_wider_reading_rescues_a_failed_answer(self) -> None:
        record, model = await self.run_goal(try_alternatives=True)
        self.assertIn("answer_alternative", model.phases)
        attempt = next(a for a in record.metadata["host_actions"] if a["action"] == "alternative_attempt")
        self.assertTrue(attempt["kept"])
        self.assertIn("read_around", attempt["strategies"])
        self.assertIn("Tamsin Vale", record.response.answer)
        self.assertNotEqual(record.answer_source.value, "host_fallback")

    async def test_switched_off_it_falls_back_as_before(self) -> None:
        record, model = await self.run_goal(try_alternatives=False)
        self.assertNotIn("answer_alternative", model.phases)
        self.assertEqual(record.answer_source.value, "host_fallback")


if __name__ == "__main__":
    unittest.main()
