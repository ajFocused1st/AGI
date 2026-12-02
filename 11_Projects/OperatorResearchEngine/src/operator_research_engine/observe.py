"""Live progress of a run: each model call and tool call, reported as it starts and ends.

The wrappers satisfy the runtime's own ports (ModelAdapter, ToolExecutor), so the runtime
is unchanged and unaware of them. They report; they never alter a request or a result.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from agi_agent_runtime.ports import ModelAdapter, ToolExecutor
from agi_contracts import (
    AgentProfile,
    ModelRequest,
    ModelResponse,
    PermissionDecision,
    ToolDefinition,
    ToolRequest,
    ToolResult,
)

Event = dict[str, Any]


class RunObserver:
    """Forwards events to whichever listener is attached; with none, events are dropped."""

    def __init__(self) -> None:
        self._listener: Callable[[Event], None] | None = None

    def attach(self, listener: Callable[[Event], None] | None) -> None:
        self._listener = listener

    def emit(self, event: Event) -> None:
        listener = self._listener
        if listener is not None:
            try:
                listener(event)
            except Exception:  # noqa: BLE001 - a display problem must never break a run
                pass


class ObservedModelAdapter:
    def __init__(self, inner: ModelAdapter, observer: RunObserver) -> None:
        self._inner = inner
        self._observer = observer

    async def generate(self, request: ModelRequest) -> ModelResponse:
        phase = str(request.metadata.get("phase") or "model")
        self._observer.emit({"type": "model_start", "phase": phase, "model": request.model})
        started = time.perf_counter()
        try:
            response = await self._inner.generate(request)
        except Exception as exc:
            self._observer.emit(
                {"type": "model_end", "phase": phase, "ok": False, "error": type(exc).__name__,
                 "ms": _ms(started)}
            )
            raise
        self._observer.emit(
            {
                "type": "model_end",
                "phase": phase,
                "ok": True,
                "ms": _ms(started),
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            }
        )
        return response


class ObservedToolExecutor:
    def __init__(self, inner: ToolExecutor, observer: RunObserver) -> None:
        self._inner = inner
        self._observer = observer

    @property
    def tools(self) -> Mapping[str, ToolDefinition]:
        return self._inner.tools

    async def execute(
        self,
        request: ToolRequest,
        *,
        agent_profile: AgentProfile,
        human_approved: bool = False,
    ) -> tuple[PermissionDecision, ToolResult]:
        self._observer.emit(
            {"type": "tool_start", "tool": request.tool_name, "arguments": _brief(request.arguments)}
        )
        started = time.perf_counter()
        decision, result = await self._inner.execute(
            request, agent_profile=agent_profile, human_approved=human_approved
        )
        self._observer.emit(
            {
                "type": "tool_end",
                "tool": request.tool_name,
                "allowed": decision.allowed,
                "ok": result.success,
                "summary": _tool_summary(result),
                "ms": _ms(started),
            }
        )
        return decision, result


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _brief(arguments: Mapping[str, Any]) -> dict[str, str]:
    return {str(key): str(value)[:160] for key, value in list(arguments.items())[:8]}


def _tool_summary(result: ToolResult) -> str:
    if not result.success:
        return (result.error or "failed")[:200]
    output = result.output or {}
    for key in ("summary", "value"):
        if output.get(key) not in (None, ""):
            return str(output[key])[:200]
    if isinstance(output.get("results"), list) and "searches_left_today" in output:
        return f"{len(output['results'])} web result(s); {output['searches_left_today']} searches left today"
    for key in ("matches", "results", "passages"):
        if isinstance(output.get(key), list):
            return f"{len(output[key])} passage(s) found"
    if output.get("relative_path"):
        return f"read {output['relative_path']}"
    return "done"
