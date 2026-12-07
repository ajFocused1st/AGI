"""Thin project facade over the shared agent runtime."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from datetime import UTC, datetime

from agi_agent_runtime import AgentRuntime, resolve_follow_up
from agi_agent_runtime.requirement_defaults import infer_task_requirements
from agi_contracts import AgentProfile, AgentRequest, AgentResponse, TaskRequirements
from agi_memory import Conversation, FindingStore, RememberedPassage, TaughtFact
from agi_tools import ReadOnlyFileReader, SkippedFile, search_scope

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
        memory: FindingStore | None = None,
        runtime_root: Path | None = None,
        folders: tuple[dict[str, str], ...] = (),
        inventory: dict[str, dict[str, list]] | None = None,
        reader: ReadOnlyFileReader | None = None,
    ) -> None:
        self._runtime = runtime
        self._profile = profile
        # Verified findings: written after an answer passes grading, recalled by the
        # memory_recall tool. None when memory is switched off.
        self.memory = memory
        # Where run logs are kept (each run's confidence is read from its log).
        self.runtime_root = runtime_root
        # Documents in the approved folders that no search will see.
        self.unreadable_files = unreadable_files
        # The document folders this engine reads: label, name, path, origin (config/library).
        self.folders = folders
        # Per folder label: files read and files skipped (with why), as of building.
        self.inventory = inventory or {}
        # The document reader, so the console can open a cited file through the same
        # root and path checks the model's reads go through.
        self.reader = reader
        self.built_at = datetime.now(UTC).isoformat(timespec="seconds")

    def folder_labels(self) -> set[str]:
        return {folder["label"] for folder in self.folders}

    @property
    def web_enabled(self) -> bool:
        """Whether this engine may search the web (configured on and allowed by the profile)."""

        return "web_search" in self._profile.allowed_tools

    @property
    def memory_enabled(self) -> bool:
        """Whether this engine recalls and records verified findings."""

        return self.memory is not None and "memory_recall" in self._profile.allowed_tools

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

    def teach(self, text: str) -> TaughtFact:
        """Store a fact the user stated ("remember that ..."); recalled as its own source."""

        if not self.memory_enabled or self.memory is None:
            raise ValueError("memory is switched off in this configuration (memory.enabled)")
        return self.memory.teach(text)

    def facts(self) -> list[TaughtFact]:
        return self.memory.facts() if self.memory_enabled and self.memory is not None else []

    def forget_fact(self, fact_id: int) -> bool:
        return bool(self.memory_enabled and self.memory is not None and self.memory.forget_fact(fact_id))

    async def resolve(self, goal: str, conversation: Conversation | None) -> str:
        """The question made to stand alone using the conversation so far (or unchanged).

        Only a question that leans on an earlier one ("and the South site?") costs a model
        call; the rewrite is then researched and graded like any question.
        """

        if conversation is None:
            return " ".join(goal.split())
        return await resolve_follow_up(
            self._runtime.model_adapter, self._profile.model, conversation.turns, goal
        )

    async def research(
        self,
        goal: str,
        *,
        requirements: TaskRequirements | None = None,
        asked_as: str | None = None,
        scope: str | None = None,
    ) -> AgentResponse:
        """Research one question. ``asked_as`` is the user's own wording when ``goal`` is
        its stand-alone rewrite; it is kept in the run record. ``scope`` is the label of
        the one document folder the user chose to search ("contracts"); every file tool
        and memory recall then reads only that folder."""

        if scope is not None and scope not in self.folder_labels():
            raise ValueError(f"no document folder labelled {scope!r}")
        metadata = {"asked_as": asked_as} if asked_as and asked_as.strip() != goal.strip() else {}
        if scope is not None:
            metadata["folder_scope"] = scope
        profile = self._profile
        if scope is not None and "web_search" in profile.allowed_tools:
            # Picking a folder means "answer from these files": no web search for this question.
            profile = profile.model_copy(
                update={"allowed_tools": [name for name in profile.allowed_tools if name != "web_search"]}
            )
        request = AgentRequest(goal=goal, agent_profile_id=profile.id, metadata=metadata)
        if requirements is None:
            # Never run ungoverned: infer conservative host-side requirements.
            usable_tools = profile.allowed_tools if self._runtime.routing_policy.allow_tools else []
            requirements = infer_task_requirements(goal, usable_tools)
        with search_scope({scope} if scope is not None else None):
            response = await self._runtime.run(request, profile, requirements=requirements)
        self._remember(goal, response)
        return response

    def _remember(self, goal: str, response: AgentResponse) -> None:
        """Keep the cited document and web passages of an answer that passed grading."""

        if self.memory is None or response.evaluation is None:
            return
        if response.evaluation.verdict.value != "passed" or response.status.value != "completed":
            return
        passages = remembered_passages(response)
        if not passages:
            return
        try:
            self.memory.remember(
                question=goal, answer=response.answer, run_id=str(response.run_id), passages=passages
            )
        except (sqlite3.Error, OSError):
            pass  # memory is an aid: a full disk or locked file must not lose the answer


_KEPT_METADATA = ("relative_path", "url", "location", "document_title", "page_age", "line_start", "line_end")


def remembered_passages(response: AgentResponse) -> list[RememberedPassage]:
    """The cited passages worth remembering: documents and web results, not calculations."""

    cited = {citation.evidence_id for citation in response.citations}
    now = datetime.now(UTC)
    passages: list[RememberedPassage] = []
    for item in response.evidence:
        source_type = item.metadata.get("source_type", "document")
        if item.evidence_id not in cited or source_type not in {"document", "web"}:
            continue
        if not item.excerpt or not item.content_sha256:
            continue
        retrieved_at = now
        first = item.metadata.get("first_retrieved_at")
        if isinstance(first, str) and first:
            try:
                retrieved_at = datetime.fromisoformat(first)  # a web result keeps its real age
            except ValueError:
                pass
        metadata = {key: item.metadata[key] for key in _KEPT_METADATA if key in item.metadata}
        metadata["first_retrieved_at"] = retrieved_at.isoformat()
        if item.locator:
            # With the path, it rebuilds the citation label the answer wrote, so a recalled
            # finding can be re-graded sentence by sentence (agi_memory.recall.recheck).
            metadata["locator"] = item.locator
        tool =str(item.metadata.get("retrieval_tool") or "")
        passages.append(
            RememberedPassage(
                source_type=str(source_type),
                source_id=item.source_id,
                source_path=item.source_path,
                excerpt=item.excerpt,
                source_hash=item.content_sha256,
                retrieval_tool=tool,
                retrieved_at=retrieved_at,
                metadata=metadata,
            )
        )
    return passages
