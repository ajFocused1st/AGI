"""Follow-up questions are made to stand alone before they are researched."""

from __future__ import annotations

import unittest

from agi_agent_runtime import Turn, leans_on_context, resolve_follow_up
from agi_contracts import ModelRequest, ModelResponse, ModelUsage

EARLIER = [Turn(question="How many litres does the North tank hold?", answer="The North tank holds 4500 litres.")]


class ScriptedRewriter:
    def __init__(self, output: object = None, fail: bool = False) -> None:
        self.output = output
        self.fail = fail
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if self.fail:
            raise TimeoutError("model unavailable")
        return ModelResponse(
            request_id=request.request_id,
            model=request.model,
            content="",
            structured_output=self.output,
            usage=ModelUsage(),
        )


class FollowUpTests(unittest.IsolatedAsyncioTestCase):
    def test_which_questions_lean_on_earlier_ones(self) -> None:
        for question in ("And the South tank?", "What about the South tank?", "When was it installed?", "Who built that one?"):
            self.assertTrue(leans_on_context(question), question)
        for question in ("How many litres does the South tank hold?", "Who leads the Lantern Audit?"):
            self.assertFalse(leans_on_context(question), question)

    def test_an_opening_why_or_an_existential_there_is_not_a_reference(self) -> None:
        for question in (
            "why is there massive flooding in the United States",
            "Are there any open orders?",
            "There are 4 tanks. How many hold water?",
        ):
            self.assertFalse(leans_on_context(question), question)
        for question in ("Why?", "why not?", "What is the weather there?", "Why did they lower it?"):
            self.assertTrue(leans_on_context(question), question)

    def test_he_or_they_in_a_question_that_names_someone_points_at_that_person(self) -> None:
        for question in (
            "In the video where Andrew Ng introduces the design patterns, what example does he use?",
            "What did Mina Chen report, and why did she change her estimate?",
        ):
            self.assertFalse(leans_on_context(question), question)
        for question in ("When was he born?", "What did they decide?", "Why did she resign?"):
            self.assertTrue(leans_on_context(question), question)

    async def test_a_follow_up_is_rewritten_to_stand_alone(self) -> None:
        model = ScriptedRewriter({"question": "How many litres does the South tank hold?"})
        resolved = await resolve_follow_up(model, "m", EARLIER, "And the South tank?")
        self.assertEqual(resolved, "How many litres does the South tank hold?")
        self.assertEqual(model.requests[0].metadata["phase"], "resolve")
        self.assertIn("North tank holds 4500", model.requests[0].messages[-1].content)

    async def test_no_model_call_without_history_or_without_a_reference(self) -> None:
        model = ScriptedRewriter({"question": "changed"})
        self.assertEqual(await resolve_follow_up(model, "m", [], "And the South tank?"), "And the South tank?")
        standalone = "How many litres does the South tank hold?"
        self.assertEqual(await resolve_follow_up(model, "m", EARLIER, standalone), standalone)
        self.assertEqual(model.requests, [])

    async def test_a_failed_or_runaway_rewrite_keeps_the_question(self) -> None:
        question = "And the South tank?"
        for model in (
            ScriptedRewriter(fail=True),
            ScriptedRewriter({"question": ""}),
            ScriptedRewriter({"answer": "2200"}),
            ScriptedRewriter({"question": "x" * 2000}),
        ):
            self.assertEqual(await resolve_follow_up(model, "m", EARLIER, question), question)


if __name__ == "__main__":
    unittest.main()
