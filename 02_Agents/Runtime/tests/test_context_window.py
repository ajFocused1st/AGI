"""A call never goes to the provider bigger than its context window.

Ollama silently cuts a prompt that does not fit ``num_ctx`` and the reply is then written
from a partial prompt; the host fits ``max_tokens`` to the room left, or refuses the call.
"""

from __future__ import annotations

import unittest

from agi_agent_runtime import BudgetExceeded, BudgetGovernor, ReasoningTier, get_routing_policy
from agi_agent_runtime.runtime import _model_telemetry
from agi_contracts import ModelMessage, ModelRequest


def _request(prompt_chars: int, max_tokens: int) -> ModelRequest:
    return ModelRequest(
        model="m",
        messages=[ModelMessage(role="user", content="x" * prompt_chars)],
        max_tokens=max_tokens,
    )


class ContextWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = get_routing_policy(ReasoningTier.STANDARD)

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

    def test_unknown_window_leaves_the_request_alone(self) -> None:
        governor = BudgetGovernor(self.policy)
        request = _request(31_000, 4096)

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


if __name__ == "__main__":
    unittest.main()
