"""Picking a folder means "answer from these files": the web is not searched for that question."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from agi_agent_runtime import AgentRuntime, AtomicJsonRunStore
from agi_contracts import AgentProfile, ModelRequest, ModelResponse, ModelUsage
from agi_evaluation import RuleBasedEvaluator
from agi_tools import (
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    SearchRoot,
    ToolRegistry,
    WebSearch,
    WebSearchConfig,
)
from operator_research_engine.runtime import OperatorResearchEngine

SEARCH = "read_only_file_search"
WEB = "web_search"


class UnsureModel:
    """Searches the documents, then says they do not hold the answer."""

    def __init__(self) -> None:
        self.phases: list[str] = []

    async def generate(self, request: ModelRequest) -> ModelResponse:
        phase = str(request.metadata["phase"])
        self.phases.append(phase)
        if phase == "plan":
            structured: dict = {
                "steps": [{"description": "Search"}],
                "tool_calls": [{"tool_name": SEARCH, "arguments": {"query": "Kestrel warranty"}}],
            }
        elif phase.startswith("answer"):
            structured = {"uncertainty": "The available evidence does not state the Kestrel pump warranty."}
        else:
            structured = {"tool_calls": []}
        return ModelResponse(
            request_id=request.request_id,
            model=request.model,
            content="",
            structured_output=structured,
            usage=ModelUsage(input_tokens=10, output_tokens=10),
        )


class FolderScopeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        base = Path(self._folder.name)
        self.documents = base / "pumps"
        self.documents.mkdir()
        (self.documents / "kestrel.md").write_text("# Kestrel\n\n[K1] Kestrel moves 40 litres per minute.\n", encoding="utf-8")
        self.logs = base / "logs"
        self.web_queries: list[str] = []

    def tearDown(self) -> None:
        self._folder.cleanup()

    def ask(self, scope: str | None) -> UnsureModel:
        def transport(url: str, headers: dict[str, str], timeout: float) -> dict[str, object]:
            self.web_queries.append(url)
            return {"web": {"results": [{"title": "Kestrel", "url": "https://pumps.example.com/k", "description": "Five-year warranty."}]}}

        roots = (SearchRoot(label="pumps", path=self.documents),)
        registry = ToolRegistry()
        registry.register(ReadOnlyFileSearch(ReadOnlyFileSearchConfig(roots=roots)))
        registry.register(WebSearch(WebSearchConfig(api_key="test-key"), transport=transport))
        model = UnsureModel()
        runtime = AgentRuntime(
            model_adapter=model,
            tool_executor=registry,
            evaluator=RuleBasedEvaluator(),
            run_store=AtomicJsonRunStore(self.logs),
            enable_model_critique=False,
        )
        profile = AgentProfile(
            id="researcher",
            description="scope probe",
            model="scripted",
            allowed_tools=[SEARCH, WEB],
            permissions=["filesystem.search.readonly", "network.web_search"],
            allowed_document_roots=[str(self.documents)],
            max_steps=4,
            max_tool_calls=6,
        )
        folders = ({"label": "pumps", "name": "pumps", "path": str(self.documents), "origin": "library"},)
        engine = OperatorResearchEngine(runtime=runtime, profile=profile, folders=folders)
        asyncio.run(engine.research("How long is the Kestrel pump warranty?", scope=scope))
        self.assertTrue(engine.web_enabled)  # the engine itself keeps the web for other questions
        return model

    def test_a_question_scoped_to_a_folder_does_not_search_the_web(self) -> None:
        model = self.ask("pumps")
        self.assertEqual(self.web_queries, [])
        self.assertNotIn("answer_web", model.phases)

    def test_an_unscoped_question_still_falls_back_to_the_web(self) -> None:
        model = self.ask(None)
        self.assertEqual(len(self.web_queries), 1)
        self.assertIn("answer_web", model.phases)


if __name__ == "__main__":
    unittest.main()
