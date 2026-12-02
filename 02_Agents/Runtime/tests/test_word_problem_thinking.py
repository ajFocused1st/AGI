"""Word problems ask the model to think first, even on tiers that do not think by default."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agi_agent_runtime import AgentRuntime, AtomicJsonRunStore, get_routing_policy
from agi_agent_runtime.requirement_defaults import infer_task_requirements
from agi_contracts import AgentProfile, AgentRequest
from agi_evaluation import RuleBasedEvaluator
from agi_ollama import ScriptedModelAdapter, ScriptedReply
from agi_tools import Calculator, ToolRegistry

SHEEP = "A farmer has 17 sheep. All but 9 run away. How many sheep are left?"


def reply(payload: dict) -> ScriptedReply:
    return ScriptedReply(content="", structured_output=payload)


class WordProblemThinkingTests(unittest.IsolatedAsyncioTestCase):
    async def run_goal(self, goal: str, tier: str = "standard") -> list:
        registry = ToolRegistry()
        registry.register(Calculator())
        adapter = ScriptedModelAdapter(
            [
                reply({"steps": [{"description": "Work it out"}], "tool_calls": [
                    {"tool_name": "calculator", "arguments": {"expression": "17 - 8"}}]}),
                *[reply({"answer": "17 - 8 = 9, so 9 are left."}) for _ in range(4)],
            ]
        )
        with tempfile.TemporaryDirectory() as logs:
            runtime = AgentRuntime(
                model_adapter=adapter,
                tool_executor=registry,
                evaluator=RuleBasedEvaluator(),
                run_store=AtomicJsonRunStore(Path(logs) / "logs"),
                enable_model_critique=False,
                routing_policy=tier,
            )
            profile = AgentProfile(
                id="researcher", description="probe", model="scripted",
                allowed_tools=["calculator"], permissions=["calculator.execute"],
            )
            await runtime.run(
                AgentRequest(goal=goal, agent_profile_id="researcher"),
                profile,
                requirements=infer_task_requirements(goal, ["calculator"]),
            )
        return adapter.requests

    async def test_a_word_problem_plan_thinks_on_standard(self) -> None:
        requests = await self.run_goal(SHEEP)
        phases = {r.metadata["phase"]: r.metadata.get("think") for r in requests}
        self.assertIs(phases["plan"], True)  # choosing the calculation is where readings go wrong
        self.assertIsNone(phases["answer"])  # reporting the result needs no thinking budget

    async def test_plain_arithmetic_does_not(self) -> None:
        requests = await self.run_goal("What is 17 - 8?")
        self.assertTrue(all("think" not in r.metadata for r in requests))

    def test_deep_reads_as_much_as_standard(self) -> None:
        self.assertGreaterEqual(
            get_routing_policy("deep").budget.max_input_tokens,
            get_routing_policy("standard").budget.max_input_tokens,
        )


if __name__ == "__main__":
    unittest.main()
