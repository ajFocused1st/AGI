"""Confidence: how far an answer can be trusted, and why, from what the run actually did.

A verdict says whether the checks passed; confidence says how much that pass is worth. An
answer that passed on the first, direct route with document citations is worth more than
one that needed a repair, rests only on web snippets, or claims that something is absent
(a search can miss a passage, so absence is never proven). The level is decided by these
recorded signals, not by asking the model how sure it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

HIGH, MEDIUM, LOW = "high", "medium", "low"


@dataclass(frozen=True)
class RunSignals:
    """What the run did, as plain facts the runtime already records."""

    verdict: str  # "passed" / "partial" / "failed"
    answer_source: str  # "model", "model_correction", "host_fallback", ...
    grounded: bool  # the task needed evidence
    cited_document_sources: int  # distinct document (or taught) sources cited
    cited_web_sources: int
    cited_computed: bool  # a calculator / table result is cited
    states_absence: bool  # the answer says the evidence does not contain something
    repaired: bool  # a repair, follow-up, alternative or bridge answer replaced the first
    composed: bool  # the host composed the calculation from checked blanks
    corrections_seen: bool  # a retrieved passage states a correction
    failed_checks: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Confidence:
    level: str
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {"level": self.level, "reasons": list(self.reasons)}


def assess(signals: RunSignals) -> Confidence:
    """High, medium or low, with the reasons that decided it."""

    if signals.verdict == "failed":
        detail = f" ({', '.join(signals.failed_checks[:3])})" if signals.failed_checks else ""
        return Confidence(LOW, (f"the answer failed its checks{detail}",))
    if signals.answer_source == "host_fallback":
        return Confidence(LOW, ("no answer passed its checks; passages are shown instead",))
    cited = signals.cited_document_sources + signals.cited_web_sources + int(signals.cited_computed)
    if signals.grounded and cited == 0:
        return Confidence(LOW, ("nothing is cited for a question about the documents",))

    caution: list[str] = []
    if signals.verdict == "partial":
        caution.append("only partly verified" + (f" ({', '.join(signals.failed_checks[:2])})" if signals.failed_checks else ""))
    if signals.states_absence:
        caution.append("it says something is not stated; a search can miss a passage")
    if signals.repaired and not signals.composed:
        caution.append("the first answer did not pass; this one came from a later attempt")
    if signals.grounded and signals.cited_web_sources and not signals.cited_document_sources and not signals.cited_computed:
        caution.append("it rests on web snippets only")
    if caution:
        return Confidence(MEDIUM, tuple(caution))

    support: list[str] = []
    if signals.cited_document_sources:
        support.append(f"cites {signals.cited_document_sources} document source(s)")
    if signals.cited_computed:
        support.append("its figure was computed by a tool")
    if signals.composed:
        support.append("composed from values each checked against its passage")
    if signals.corrections_seen:
        support.append("corrections in the sources were taken into account")
    if not support:
        support.append("passed every check")
    return Confidence(HIGH, tuple(support))
