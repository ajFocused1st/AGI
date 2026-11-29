"""A call never goes to the provider bigger than its context window.

Ollama silently cuts a prompt that does not fit ``num_ctx`` and the reply is then written
from a partial prompt; the host fits ``max_tokens`` to the room left, or refuses the call.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agi_agent_runtime import (
    AgentRuntime,
    AtomicJsonRunStore,
    BudgetExceeded,
    BudgetGovernor,
    ReasoningTier,
    get_routing_policy,
)
from agi_agent_runtime.runtime import _model_telemetry
from agi_contracts import AgentProfile, AgentRequest, ModelMessage, ModelRequest
from agi_evaluation import RuleBasedEvaluator
from agi_ollama import ScriptedModelAdapter, ScriptedReply
from agi_tools import ToolRegistry


def _request(prompt_chars: int, max_tokens: int) -> ModelRequest:
    return ModelRequest(
        model="m",
        messages=[ModelMessage(role="user", content="x" * prompt_chars)],
        max_tokens=max_tokens,
    )


class ContextWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        # DEEP's 4,096-token reply budget leaves the context window as the only limit here.
        self.policy = get_routing_policy(ReasoningTier.DEEP)
        self.standard = get_routing_policy(ReasoningTier.STANDARD)
        # The input-budget tests below are written for a 16,384-token run budget.
        self.small_input = self.standard.model_copy(
            update={"budget": self.standard.budget.model_copy(update={"max_input_tokens": 16_384})}
        )

    def test_request_that_fits_is_sent_unchanged(self) -> None:
        governor = BudgetGovernor(self.policy, context_tokens=8192)
        request = _request(4000, 4096)  # ~1,000 prompt tokens

        sent = governor.reserve_model_request("answer", request)

        self.assertIs(sent, request)
        self.assertFalse([e for e in governor.ledger.events if e.kind == "context_window"])

    def test_reply_room_is_lowered_to_fit_and_recorded(self) -> None:
        governor = BudgetGovernor(self.policy, context_tokens=8192)
        request = _request(20_000, 4096)  # ~5,000 prompt tokens + 8 overhead

        sent = governor.reserve_model_request("answer", request)

        self.assertEqual(sent.max_tokens, 8192 - 5008)
        self.assertEqual(sent.request_id, request.request_id)
        event = next(e for e in governor.ledger.events if e.kind == "context_window")
        self.assertTrue(event.accepted)
        self.assertIn("max_tokens lowered 4096 -> 3184", event.reason)
        self.assertEqual(governor.ledger.model_attempts, 1)

    def test_prompt_that_cannot_fit_is_refused_before_the_call(self) -> None:
        governor = BudgetGovernor(self.policy, context_tokens=8192)

        with self.assertRaisesRegex(BudgetExceeded, "context window exceeded"):
            governor.reserve_model_request("answer", _request(31_000, 4096))

        self.assertEqual(governor.ledger.model_attempts, 0)
        event = next(e for e in governor.ledger.events if e.kind == "context_window")
        self.assertFalse(event.accepted)

    def test_reply_limit_never_exceeds_the_runs_remaining_reply_budget(self) -> None:
        from agi_contracts import ModelUsage

        governor = BudgetGovernor(self.standard)  # 2,048 reply tokens per run
        governor.record_model_usage("answer", ModelUsage(input_tokens=1000, output_tokens=1300))

        sent = governor.reserve_model_request("answer_total", _request(4000, 1024))

        self.assertEqual(sent.max_tokens, 2048 - 1300)
        event = next(e for e in governor.ledger.events if e.kind == "output_budget")
        self.assertTrue(event.accepted)

    def test_call_refused_when_the_reply_budget_is_spent(self) -> None:
        from agi_contracts import ModelUsage

        governor = BudgetGovernor(self.standard)
        governor.record_model_usage("answer", ModelUsage(input_tokens=1000, output_tokens=2000))

        with self.assertRaisesRegex(BudgetExceeded, "nearly spent"):
            governor.reserve_model_request("answer_total", _request(4000, 1024))

    def test_input_check_learns_how_far_the_estimate_undercounts(self) -> None:
        from agi_contracts import ModelUsage

        governor = BudgetGovernor(self.small_input)  # 16,384 input tokens per run
        first = _request(16_000, 512)  # estimated 4,008 tokens
        governor.record_model_usage(
            "answer", ModelUsage(input_tokens=4400, output_tokens=100), request=first
        )
        governor.record_model_usage("observe", ModelUsage(input_tokens=7600, output_tokens=100))

        # 4,008 estimated would fit the 4,384 left; scaled by the ~10% undercount it does not.
        with self.assertRaisesRegex(BudgetExceeded, "pre-flight input token"):
            governor.reserve_model_call("answer_correction", _request(16_000, 512))

    def test_no_optional_call_without_input_room_for_a_prompt_like_the_last(self) -> None:
        from agi_contracts import ModelUsage

        governor = BudgetGovernor(self.small_input)
        governor.record_model_usage("plan", ModelUsage(input_tokens=7000, output_tokens=200))
        governor.record_model_usage("answer", ModelUsage(input_tokens=4000, output_tokens=400))
        self.assertTrue(governor.room_for_optional_call())  # 5,384 left >= 4,000 * 1.15

        governor.record_model_usage("answer", ModelUsage(input_tokens=600, output_tokens=100))
        # 4,784 left is enough for the last 600-token prompt, so a small call still fits.
        self.assertTrue(governor.room_for_optional_call())
        governor.record_model_usage("answer", ModelUsage(input_tokens=3500, output_tokens=100))
        self.assertFalse(governor.room_for_optional_call())  # 1,284 left < 3,500 * 1.15

    def test_unknown_window_leaves_the_request_alone(self) -> None:
        governor = BudgetGovernor(self.policy)
        request = _request(31_000, 1024)  # within the run's 2,048 reply tokens

        self.assertIs(governor.reserve_model_request("answer", request), request)


class InferenceTimingTests(unittest.TestCase):
    def test_timing_and_stop_reason_are_kept(self) -> None:
        telemetry = _model_telemetry(
            "answer",
            {
                "done_reason": "length",
                "total_duration_ns": 9_000,
                "load_duration_ns": 1_000,
                "prompt_eval_duration_ns": 5_000,
                "eval_duration_ns": 3_000,
                "structured_output": {"first_attempt_valid": True, "final_valid": True},
            },
        )

        assert telemetry is not None
        self.assertEqual(telemetry["prompt_eval_duration_ns"], 5_000)
        self.assertEqual(telemetry["eval_duration_ns"], 3_000)
        self.assertEqual(telemetry["load_duration_ns"], 1_000)
        self.assertEqual(telemetry["done_reason"], "length")
        self.assertTrue(telemetry["output_cut_off"])
        self.assertTrue(telemetry["first_attempt_valid"])

    def test_runpod_latency_is_kept(self) -> None:
        telemetry = _model_telemetry(
            "plan", {"latency_ms": 812.5, "structured_output": {"final_valid": True}}
        )

        assert telemetry is not None
        self.assertEqual(telemetry["latency_ms"], 812.5)
        self.assertNotIn("output_cut_off", telemetry)


class ConfiguredCallSettingsTests(unittest.IsolatedAsyncioTestCase):
    """The config's temperature and max_tokens are the values every model call uses."""

    async def test_configured_temperature_and_reply_ceiling_reach_every_call(self) -> None:
        adapter = ScriptedModelAdapter(
            [
                ScriptedReply(content="", structured_output={"steps": [{"description": "Answer"}], "tool_calls": []}),
                ScriptedReply(content="", structured_output={"answer": "Hello."}),
            ]
        )
        with tempfile.TemporaryDirectory() as logs:
            runtime = AgentRuntime(
                model_adapter=adapter,
                tool_executor=ToolRegistry(),
                evaluator=RuleBasedEvaluator(),
                run_store=AtomicJsonRunStore(Path(logs) / "logs"),
                enable_model_critique=False,
                temperature=0.1,
                max_output_tokens=1200,
            )
            await runtime.run(
                AgentRequest(goal="Say hello.", agent_profile_id="researcher"),
                AgentProfile(id="researcher", description="config probe", model="scripted"),
            )

        self.assertGreaterEqual(len(adapter.requests), 2)
        for request in adapter.requests:
            with self.subTest(phase=request.metadata.get("phase")):
                self.assertEqual(request.temperature, 0.1)
                self.assertLessEqual(request.max_tokens, 1200)
        # The plan step asks for 2,048 and is held to the configured 1,200.
        self.assertEqual(adapter.requests[0].max_tokens, 1200)


if __name__ == "__main__":
    unittest.main()
