"""The memory_recall tool: facts the user taught, and passages from past verified
findings re-checked before use.

A remembered document passage is offered only while its file is unchanged (same SHA-256
as when it was cited). A remembered web result is offered only while it is younger than
the configured age. Everything else is dropped and counted, never shown.
"""

from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agi_contracts import EvidenceReference, RiskLevel
from agi_evaluation import finding_problems
from agi_tools import BaseTool, in_scope
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .store import Finding, FindingStore

MAX_QUERY_LENGTH = 400
MAX_HASHED_BYTES = 104_857_600  # matches the largest document the search will read


class MemoryRecallInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=MAX_QUERY_LENGTH)

    @field_validator("query")
    @classmethod
    def single_line(cls, value: str) -> str:
        return " ".join(value.replace("\x00", " ").split())


class RecalledPassage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: str
    source_id: str
    source_path: str
    excerpt: str
    content_sha256: str
    original_tool: str
    remembered_at: str
    past_question: str
    metadata: dict[str, object]


class MemoryRecallOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    passages: list[RecalledPassage]
    findings_matched: int
    dropped_changed_files: int
    dropped_old_web_results: int
    # Findings today's checks would fail (e.g. a title credited to the wrong author), and
    # passages that were cited only for sentences they do not mention.
    dropped_failed_recheck: int = 0


@dataclass(frozen=True)
class MemoryRecallConfig:
    # root label -> folder, the same labels the document search uses ("documents1").
    roots: dict[str, Path]
    max_passages: int = 8
    max_findings: int = 3
    max_web_age_days: int = 30
    max_facts: int = 5


class MemoryRecall(BaseTool[MemoryRecallInput, MemoryRecallOutput]):
    """Recall evidence that answered similar questions before, if it still holds."""

    name = "memory_recall"
    description = (
        "Recall passages that supported verified answers to similar past questions. Each "
        "passage is re-checked against its current file first; changed files are dropped."
    )
    risk_level = RiskLevel.LOW
    permissions_required = ("memory.read",)
    human_approval_required = False
    timeout_seconds = 30.0
    input_model = MemoryRecallInput
    output_model = MemoryRecallOutput

    def __init__(self, store: FindingStore, config: MemoryRecallConfig) -> None:
        self._store = store
        self._config = config
        self._roots = {label: path.resolve() for label, path in config.roots.items()}
        self._hashes: dict[tuple[str, int, int], str] = {}
        self._lock = threading.Lock()

    async def run(self, tool_input: MemoryRecallInput) -> MemoryRecallOutput:
        findings = self._store.related(tool_input.query, limit=self._config.max_findings)
        now = datetime.now(UTC)
        oldest_web = now - timedelta(days=self._config.max_web_age_days)
        # The user's own statements come first, each as its own citable source.
        passages: list[RecalledPassage] = [
            RecalledPassage(
                source_type="taught",
                source_id=f"taught:fact-{fact.fact_id}",
                source_path=f"Taught by you (fact {fact.fact_id})",
                excerpt=fact.text,
                content_sha256=hashlib.sha256(fact.text.encode("utf-8")).hexdigest(),
                original_tool="taught",
                remembered_at=fact.created_at.isoformat(),
                past_question="",
                metadata={
                    "relative_path": f"Taught by you (fact {fact.fact_id})",
                    "location": f"taught {fact.created_at.date().isoformat()}",
                    "fact_id": fact.fact_id,
                },
            )
            for fact in self._store.related_facts(tool_input.query, limit=self._config.max_facts)
        ]
        seen: set[tuple[str, str]] = set()
        changed = old = failed = 0
        for finding in findings:
            problems, misfit = recheck(finding)
            if problems:
                failed += len(finding.passages)
                continue
            for item in finding.passages:
                key = (item.source_id, item.excerpt)
                if key in seen:
                    continue
                if _label(item.source_path, item.metadata) in misfit:
                    failed += 1
                    continue
                seen.add(key)
                if item.source_type == "web":
                    if item.retrieved_at < oldest_web:
                        old += 1
                        continue
                elif item.source_type == "document":
                    if not in_scope(item.source_id.partition(":")[0]):
                        continue  # a folder this question was not allowed to read
                    if not self._unchanged(item.source_id, item.metadata, item.source_hash):
                        changed += 1
                        continue
                else:
                    continue
                if len(passages) < self._config.max_passages + self._config.max_facts:
                    passages.append(
                        RecalledPassage(
                            source_type=item.source_type,
                            source_id=item.source_id,
                            source_path=item.source_path,
                            excerpt=item.excerpt,
                            content_sha256=item.source_hash,
                            original_tool=item.retrieval_tool,
                            remembered_at=finding.created_at.isoformat(),
                            past_question=finding.question[:300],
                            metadata=dict(item.metadata),
                        )
                    )
        return MemoryRecallOutput(
            query=tool_input.query,
            passages=passages,
            findings_matched=len(findings),
            dropped_changed_files=changed,
            dropped_old_web_results=old,
            dropped_failed_recheck=failed,
        )

    def _unchanged(self, source_id: str, metadata: dict[str, object], expected: str) -> bool:
        label, separator, _ = source_id.partition(":")
        relative = metadata.get("relative_path")
        root = self._roots.get(label) if separator else None
        if root is None or not isinstance(relative, str) or not relative:
            return False
        candidate = (root / relative).resolve()
        try:
            if os.path.commonpath((str(candidate), str(root))) != str(root):
                return False  # never look outside the document folder
            stat = candidate.stat()
        except (OSError, ValueError):
            return False
        if not candidate.is_file() or stat.st_size > MAX_HASHED_BYTES:
            return False
        cache_key = (str(candidate), stat.st_size, stat.st_mtime_ns)
        with self._lock:
            digest = self._hashes.get(cache_key)
        if digest is None:
            try:
                digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            except OSError:
                return False
            with self._lock:
                self._hashes[cache_key] = digest
        return digest == expected


def _label(source_path: str, metadata: dict[str, object]) -> str:
    """The citation label the answer wrote for this passage: "<path> (<location>)"."""

    return " ".join(f"{source_path} ({_locator(metadata)})".split())


def _locator(metadata: dict[str, object]) -> str:
    """Where in the source the passage was: stored since 2026-12-02; older findings kept
    only a web page's location or a document's line numbers."""

    for key in ("locator", "location"):
        if isinstance(metadata.get(key), str) and metadata[key]:
            return str(metadata[key])
    start, end = metadata.get("line_start"), metadata.get("line_end")
    if isinstance(start, int) and isinstance(end, int):
        return f"lines {start}-{end}"
    return "source"


def recheck(finding: Finding) -> tuple[list[str], set[str]]:
    """Today's grading of a remembered finding: (problems, labels of passages that fit nothing).

    Findings were saved when their answers passed the checks of their day. A check added
    since (a title credited to the wrong author, a citation beside a sentence it never
    mentions) applies to them too, so a bad finding stops being recalled the moment the
    grader learns to spot it.
    """

    evidence = []
    for item in finding.passages:
        try:
            evidence.append(
                EvidenceReference(
                    source_id=item.source_id,
                    source_path=item.source_path,
                    locator=_locator(item.metadata),
                    excerpt=item.excerpt,
                    metadata={"source_type": item.source_type, **item.metadata},
                )
            )
        except ValueError:
            continue
    if not evidence:
        return [], set()
    return finding_problems(finding.question, finding.answer, evidence)
