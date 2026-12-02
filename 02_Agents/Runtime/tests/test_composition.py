"""A calculation over several document facts is composed from checked blanks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agi_agent_runtime import AgentRuntime, AtomicJsonRunStore
from agi_contracts import AgentProfile, AgentRequest, ModelRequest, ModelResponse, ModelUsage, RunRecord, TaskRequirements
from agi_evaluation import RuleBasedEvaluator
from agi_tools import Calculator, ReadOnlyFileSearch, ReadOnlyFileSearchConfig, SearchRoot, ToolRegistry

SEARCH = "read_only_file_search"
GOAL = "What is the total cost of order 77 at the listed prices, including the delivery fee?"


class ComposingModel:
    """Plans, then writes blanks, then names values (one deliberately wrong), then answers."""

    def __init__(self, wrong_value: bool = False) -> None:
        self.phases: list[str] = []
        self.wrong_value = wrong_value

    async def generate(self, request: ModelRequest) -> ModelResponse:
        phase = str(request.metadata["phase"])
        self.phases.append(phase)
        payload = json.loads(request.messages[-1].content)
        if phase == "plan":
            out: dict = {"steps": [{"description": "Find the order"}], "tool_calls": [
                {"tool_name": SEARCH, "arguments": {"query": "order 77"}}]}
        elif phase == "decompose":
            out = {"formula": "qty_lamp * price_lamp + fee", "slots": [
                {"name": "qty_lamp", "describe": "lamps on order 77", "search": "order 77 lamps"},
                {"name": "price_lamp", "describe": "unit price of the lamp", "search": "lamp unit price"},
                {"name": "fee", "describe": "corrected delivery fee", "search": "delivery fee corrected"}]}
        elif phase == "extract":
            ids = {item["excerpt"].split(" ")[0]: item["evidence_id"] for item in payload["evidence"]}
            out = {"values": [
                {"name": "qty_lamp", "value": "12", "evidence_id": ids.get("Order")},
                {"name": "price_lamp", "value": "99" if self.wrong_value else "25", "evidence_id": ids.get("Price")},
                {"name": "fee", "value": "18", "evidence_id": ids.get("Delivery")}]}
        elif phase.startswith("answer"):
            calc = next((item for item in payload["evidence"] if item["source"].startswith("tool:calculator")), None)
            if calc is None:
                return ModelResponse(request_id=request.request_id, model=request.model, content="",
                                     structured_output={"uncertainty": "The available evidence does not contain the total."},
                                     usage=ModelUsage(input_tokens=10, output_tokens=10))
            out = {"answer": "Order 77 costs 318 in total.", "claims": [
                {"text": "Order 77 costs 318 in total.", "evidence_ids": [calc["evidence_id"]]}],
                "cited_evidence_ids": [calc["evidence_id"]]}
        else:
            out = {"tool_calls": []}
        return ModelResponse(request_id=request.request_id, model=request.model, content="",
                             structured_output=out, usage=ModelUsage(input_tokens=10, output_tokens=10))


class CompositionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        root = Path(self._folder.name) / "documents"
        root.mkdir()
        (root / "order.txt").write_text("Order 77: 12 lamps for the north hall.\n", encoding="utf-8")
        (root / "prices.txt").write_text("Price list: the lamp unit price is 25.\n", encoding="utf-8")
        (root / "fees.txt").write_text(
            "Delivery fee for order 77 was quoted at 30. A correction brings the delivery fee down to 18.\n",
            encoding="utf-8",
        )
        self.root = root
        self.logs = Path(self._folder.name) / "logs"

    def tearDown(self) -> None:
        self._folder.cleanup()

    async def run_goal(self, model: ComposingModel) -> RunRecord:
        registry = ToolRegistry()
        registry.register(ReadOnlyFileSearch(ReadOnlyFileSearchConfig(roots=(SearchRoot(label="documents1", path=self.root),))))
        registry.register(Calculator())
        runtime = AgentRuntime(
            model_adapter=model, tool_executor=registry, evaluator=RuleBasedEvaluator(),
            run_store=AtomicJsonRunStore(self.logs), enable_model_critique=False, compose_calculations=True,
        )
        profile = AgentProfile(
            id="researcher", description="composition probe", model="scripted",
            allowed_tools=[SEARCH, "calculator"], permissions=["filesystem.search.readonly", "calculator.execute"],
            allowed_document_roots=[str(self.root)], max_steps=6, max_tool_calls=8,
        )
        requirements = TaskRequirements(required_capabilities=[SEARCH, "calculator"], requires_grounding=True)
        response = await runtime.run(AgentRequest(goal=GOAL, agent_profile_id="researcher"), profile, requirements=requirements)
        return RunRecord.model_validate_json((self.logs / str(response.run_id) / "run.json").read_text(encoding="utf-8"))

    async def test_blanks_are_found_checked_and_computed(self) -> None:
        model = ComposingModel()
        record = await self.run_goal(model)
        composed = [action for action in record.metadata["host_actions"] if action.get("action") == "composed"]
        self.assertEqual(len(composed), 1)
        self.assertEqual(composed[0]["values"], {"qty_lamp": "12", "price_lamp": "25", "fee": "18"})
        self.assertEqual(composed[0]["expression"], "12 * 25 + 18")
        self.assertEqual(composed[0]["result"], 318)
        self.assertIn("decompose", model.phases)
        self.assertIn("extract", model.phases)

    async def test_a_value_its_passage_does_not_state_stops_the_composition(self) -> None:
        record = await self.run_goal(ComposingModel(wrong_value=True))
        actions = [action["action"] for action in record.metadata["host_actions"]]
        self.assertNotIn("composed", actions)
        self.assertIn("composition_incomplete", actions)
        self.assertFalse(any(r.tool_name == "calculator" and "99" in str(r.output) for r in record.tool_results))


if __name__ == "__main__":
    unittest.main()
