"""Thin project facade over the shared agent runtime."""

from __future__ import annotations

from agi_agent_runtime import AgentRuntime
from agi_agent_runtime.requirement_defaults import infer_task_requirements
from agi_contracts import AgentProfile, AgentRequest, AgentResponse, TaskRequirements
from agi_tools import SkippedFile

_SKIP_REASONS = {
    "unsupported_type": "this file type cannot be searched yet",
    "too_large": "larger than the size limit",
    "not_text": "not readable as text",
    "no_text_layer": "a scanned PDF with no text layer; reading it needs OCR",
}


class OperatorResearchEngine:
    def __init__(
        self,
        *,
        runtime: AgentRuntime,
        profile: AgentProfile,
        unreadable_files: tuple[SkippedFile, ...] = (),
    ) -> None:
        self._runtime = runtime
        self._profile = profile
        # Documents in the approved folders that no search will see.
        self.unreadable_files = unreadable_files

    @property
    def web_enabled(self) -> bool:
        """Whether this engine may search the web (configured on and allowed by the profile)."""

        return "web_search" in self._profile.allowed_tools

    def unreadable_files_notice(self) -> str | None:
        """One line per document the search cannot read, or None when it reads them all."""

        if not self.unreadable_files:
            return None
        lines = [
            f"Note: {len(self.unreadable_files)} file(s) in the document folders cannot be searched:"
        ]
        lines += [
            f"  - {item.relative_path} ({_SKIP_REASONS.get(item.reason, item.reason)})"
            for item in self.unreadable_files
        ]
        return "\n".join(lines)

    async def research(
        self, goal: str, *, requirements: TaskRequirements | None = None
    ) -> AgentResponse:
        request = AgentRequest(goal=goal, agent_profile_id=self._profile.id)
        if requirements is None:
            # Never run ungoverned: infer conservative host-side requirements.
            usable_tools = (
                self._profile.allowed_tools if self._runtime.routing_policy.allow_tools else []
            )
            requirements = infer_task_requirements(goal, usable_tools)
        return await self._runtime.run(request, self._profile, requirements=requirements)
