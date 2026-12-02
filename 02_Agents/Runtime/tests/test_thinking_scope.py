"""On tiers that think by default, only the steps that weigh what to do next think."""

from __future__ import annotations

import unittest

from agi_agent_runtime.runtime import _ThinkingScope
from agi_contracts import ModelMessage, ModelRequest


class Recorder:
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> str:
        self.requests.append(request)
        return "ok"


def _request(metadata: dict) -> ModelRequest:
    return ModelRequest(model="m", messages=[ModelMessage(role="user", content="q")], metadata=metadata)


class ThinkingScopeTests(unittest.IsolatedAsyncioTestCase):
    async def test_answer_and_review_steps_do_not_think(self) -> None:
        inner = Recorder()
        model = _ThinkingScope(inner)
        for phase in ("answer", "answer_web", "answer_correction", "critique", "decompose", "resolve"):
            await model.generate(_request({"phase": phase}))
        self.assertTrue(all(request.metadata["think"] is False for request in inner.requests))

    async def test_planning_steps_keep_the_tier_default(self) -> None:
        inner = Recorder()
        model = _ThinkingScope(inner)
        for phase in ("plan", "plan_correction", "observe"):
            await model.generate(_request({"phase": phase}))
        self.assertTrue(all("think" not in request.metadata for request in inner.requests))

    async def test_a_request_that_chooses_keeps_its_choice(self) -> None:
        inner = Recorder()
        await _ThinkingScope(inner).generate(_request({"phase": "extract", "think": True}))
        self.assertIs(inner.requests[0].metadata["think"], True)


if __name__ == "__main__":
    unittest.main()
