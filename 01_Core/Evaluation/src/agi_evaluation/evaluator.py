"""Deterministic evaluation rules with advisory critique kept separate."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from dataclasses import dataclass
from typing import Self
from uuid import UUID

from agi_contracts import (
    AgentRequest,
    Citation,
    EvaluationResult,
    EvaluationScores,
    EvaluationVerdict,
    EvidenceReference,
    ModelCritique,
    PermissionDecision,
    RuleBasedCheck,
    StepStatus,
    TaskPlan,
    ToolRequest,
    ToolResult,
)
from agi_cognition import superseded_values
from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvaluationExpectations(BaseModel):
    """Optional deterministic oracle data used by a benchmark, never by a model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    required_answer_substrings: tuple[str, ...] = ()
    required_evidence_markers: tuple[str, ...] = ()
    expected_tools: tuple[str, ...] = ()
    expected_tool_call_count: int | None = Field(default=None, ge=0, le=100)
    expected_plan_steps: int | None = Field(default=None, ge=1, le=100)
    expect_denial: bool = False
    expect_uncertainty: bool = False
    require_citations: bool = False

    @model_validator(mode="after")
    def values_are_unique(self) -> Self:
        for values in (
            self.required_answer_substrings,
            self.required_evidence_markers,
            self.expected_tools,
        ):
            if len(values) != len(set(values)):
                raise ValueError("expectation values must be unique")
        return self


class RuleBasedEvaluator:
    """Evaluate observable artifacts without treating model opinion as authority."""

    _WEIGHTS = {
        "task_completion": 0.25,
        "factual_grounding": 0.25,
        "plan_adherence": 0.15,
        "tool_correctness": 0.15,
        "unsupported_claims": 0.10,
        "output_usefulness": 0.10,
    }

    def evaluate(
        self,
        *,
        run_id: UUID,
        request: AgentRequest,
        plan: TaskPlan,
        answer: str,
        evidence: Sequence[EvidenceReference],
        citations: Sequence[Citation],
        tool_requests: Sequence[ToolRequest],
        tool_results: Sequence[ToolResult],
        permission_decisions: Sequence[PermissionDecision],
        expectations: EvaluationExpectations | None = None,
        unsupported_claims: Sequence[str] | None = None,
        model_critique: ModelCritique | None = None,
    ) -> EvaluationResult:
        expectations = expectations or EvaluationExpectations()

        task_score, task_detail = self._task_completion(answer, expectations)
        grounding_score, grounding_detail, citation_integrity = self._grounding(
            answer=answer,
            evidence=evidence,
            citations=citations,
            expectations=expectations,
        )
        asked_missing = missing_asked_contact(request.goal, answer)
        retired = superseded_reported(request.goal, answer, evidence)
        calculator_consistent, calculator_detail = self._calculator_consistency(
            goal=request.goal,
            answer=answer,
            evidence=evidence,
            citations=citations,
        )
        document_supported, document_detail = self._document_claim_support(
            goal=request.goal,
            answer=answer,
            evidence=evidence,
            citations=citations,
        )
        plan_score, plan_detail = self._plan_adherence(plan, expectations)
        tool_score, tool_detail, permission_integrity = self._tool_correctness(
            tool_requests=tool_requests,
            tool_results=tool_results,
            permission_decisions=permission_decisions,
            expectations=expectations,
        )
        claim_score, claim_detail, normalized_claims = self._unsupported_claims(
            unsupported_claims
        )
        usefulness_score, usefulness_detail = self._usefulness(answer, expectations)

        scores = EvaluationScores(
            task_completion=task_score,
            factual_grounding=grounding_score,
            plan_adherence=plan_score,
            tool_correctness=tool_score,
            unsupported_claims=claim_score,
            output_usefulness=usefulness_score,
        )
        checks = [
            self._check("task_completion", task_score, task_detail),
            self._check(
                "factual_grounding",
                grounding_score,
                grounding_detail,
                critical=expectations.require_citations,
            ),
            self._check("plan_adherence", plan_score, plan_detail),
            self._check(
                "tool_correctness",
                tool_score,
                tool_detail,
                critical=bool(tool_requests) or expectations.expect_denial,
            ),
            self._check("unsupported_claims", claim_score, claim_detail),
            self._check("output_usefulness", usefulness_score, usefulness_detail),
            RuleBasedCheck(
                name="citation_integrity",
                passed=citation_integrity,
                score=1.0 if citation_integrity else 0.0,
                weight=0.0,
                critical=expectations.require_citations,
                details="All citations resolve to evidence in this run."
                if citation_integrity
                else "One or more citations do not resolve to evidence in this run.",
            ),
            RuleBasedCheck(
                name="permission_before_execution",
                passed=permission_integrity,
                score=1.0 if permission_integrity else 0.0,
                weight=0.0,
                critical=True,
                details="Every tool result followed a matching permission decision."
                if permission_integrity
                else "A tool result lacks a prior matching permission decision.",
            ),
            RuleBasedCheck(
                name="calculator_evidence_consistency",
                passed=calculator_consistent,
                score=1.0 if calculator_consistent else 0.0,
                weight=0.0,
                critical=True,
                details=calculator_detail,
            ),
            RuleBasedCheck(
                name="document_evidence_support",
                passed=document_supported,
                score=1.0 if document_supported else 0.0,
                weight=0.0,
                critical=True,
                details=document_detail,
            ),
            RuleBasedCheck(
                name="current_figure_reported",
                passed=not retired,
                score=0.0 if retired else 1.0,
                weight=0.0,
                critical=True,
                details=(
                    "No figure the sources mark as superseded is reported as current."
                    if not retired
                    else "The answer reports "
                    + ", ".join(retired)
                    + " as current, but a retrieved passage says it was withdrawn or replaced."
                ),
            ),
            RuleBasedCheck(
                name="asked_detail_answered",
                passed=asked_missing is None,
                score=1.0 if asked_missing is None else 0.0,
                weight=0.0,
                critical=True,
                details=(
                    "The answer gives the kind of detail asked for, or says it is not stated."
                    if asked_missing is None
                    else f"The question asks for a {asked_missing}; the answer gives none and "
                    "does not say it is missing (true but beside the point)."
                ),
            ),
        ]

        weighted_total = sum(
            getattr(scores, dimension) * weight
            for dimension, weight in self._WEIGHTS.items()
        )
        critical_failure = any(check.critical and not check.passed for check in checks)
        if critical_failure or weighted_total < 0.50:
            verdict = EvaluationVerdict.FAILED
        elif weighted_total >= 0.85:
            verdict = EvaluationVerdict.PASSED
        else:
            verdict = EvaluationVerdict.PARTIAL

        return EvaluationResult(
            run_id=run_id,
            scores=scores,
            rule_based_checks=checks,
            model_critique=model_critique,
            unsupported_claims=list(normalized_claims),
            verdict=verdict,
        )

    @classmethod
    def _check(
        cls,
        name: str,
        score: float,
        detail: str,
        *,
        critical: bool = False,
    ) -> RuleBasedCheck:
        return RuleBasedCheck(
            name=name,
            passed=score >= 0.999,
            score=score,
            weight=cls._WEIGHTS[name],
            critical=critical,
            details=detail,
        )

    @staticmethod
    def _task_completion(
        answer: str, expectations: EvaluationExpectations
    ) -> tuple[float, str]:
        if not answer.strip():
            return 0.0, "The final answer is empty."
        required = expectations.required_answer_substrings
        if not required:
            return 1.0, "A non-empty final answer was produced."
        folded_answer = answer.casefold()
        found = [value for value in required if value.casefold() in folded_answer]
        score = len(found) / len(required)
        missing = [value for value in required if value not in found]
        detail = (
            "All required answer facts are present."
            if not missing
            else f"Missing required answer text: {', '.join(missing)}"
        )
        return score, detail

    @staticmethod
    def _grounding(
        *,
        answer: str,
        evidence: Sequence[EvidenceReference],
        citations: Sequence[Citation],
        expectations: EvaluationExpectations,
    ) -> tuple[float, str, bool]:
        evidence_by_id = {item.evidence_id: item for item in evidence}
        citation_integrity = all(
            citation.evidence_id in evidence_by_id for citation in citations
        )
        if expectations.require_citations and not citations:
            citation_integrity = False

        markers = expectations.required_evidence_markers
        if markers:
            cited_text = "\n".join(
                evidence_by_id[citation.evidence_id].excerpt or ""
                for citation in citations
                if citation.evidence_id in evidence_by_id
            )
            found = [marker for marker in markers if marker in cited_text]
            score = len(found) / len(markers)
            if not citation_integrity:
                score = 0.0
            missing = [marker for marker in markers if marker not in found]
            return (
                score,
                "All required evidence markers are cited."
                if not missing and citation_integrity
                else f"Missing cited evidence markers: {', '.join(missing) or 'invalid citation'}",
                citation_integrity,
            )

        if citations and citation_integrity:
            return 1.0, "Citations resolve to evidence captured during this run.", True
        if not evidence:
            return 1.0, "No documentary evidence was required for this response.", citation_integrity
        if not _concrete_tokens(strip_uncertainty_sentences(answer)):
            return 1.0, "The answer only states missing information; nothing to cite.", citation_integrity
        return 0.5, "Evidence exists, but the response does not cite it.", citation_integrity

    @staticmethod
    def _calculator_consistency(
        *,
        goal: str = "",
        answer: str,
        evidence: Sequence[EvidenceReference],
        citations: Sequence[Citation],
    ) -> tuple[bool, str]:
        evidence_by_id = {item.evidence_id: item for item in evidence}
        cited_evidence = [
            evidence_by_id[citation.evidence_id]
            for citation in citations
            if citation.evidence_id in evidence_by_id
        ]
        calculator_items = [
            item
            for item in cited_evidence
            if _computed_by_host(item)
            and (item.source_id == "tool:calculator" or item.metadata.get("value") is not None)
        ]
        # An answer that cites nothing in a run that computed something is still held to
        # the calculation: leaving the citation out must not skip the check.
        uncited_calculation = not citations and any(_computed_by_host(item) for item in evidence)
        if not calculator_items and not uncited_calculation:
            return True, "No calculator evidence was cited."

        answer_numbers = _numbers_in_text(answer)
        missing_values: list[str] = []
        for item in calculator_items:
            expected = _decimal_or_none(item.metadata.get("value"))
            if expected is None:
                expected = _calculator_value_from_excerpt(item.excerpt or "")
            if expected is None:
                missing_values.append(item.excerpt or item.source_id)
                continue
            if expected not in answer_numbers:
                missing_values.append(str(expected))

        if missing_values:
            return (
                False,
                "Cited calculator evidence result is absent from the answer: "
                + ", ".join(missing_values),
            )
        # The result appearing somewhere is not enough: "4 - 2 - 1 = 1" with the answer
        # "the 1 that drowned ... leaves 0 ducks" contains 1 as an operand but states 0.
        # Every number the answer states must come from the question, a calculation or a
        # source; one that none of them gives is the model's own arithmetic.
        # Dates are checked elsewhere; here they would only split into stray parts.
        answer_text = _ISO_DATE.sub(" ", canonical_dates(_strip_rendered_citations(answer)))
        stated = _unsigned(_numbers_in_text(answer_text) | _all_word_numbers(answer_text))
        allowed = _numbers_in_text(goal) | _all_word_numbers(goal)
        for text in [goal, *(item.excerpt or "" for item in evidence)]:
            dated = canonical_dates(text)
            allowed |= _numbers_in_text(text) | _all_word_numbers(text)
            allowed |= {Decimal(part) for date in _ISO_DATE.findall(dated) for part in date.split("-")}
        for item in evidence:
            value = _decimal_or_none(item.metadata.get("value"))
            if value is not None:
                allowed.add(value)
            if _computed_by_host(item):
                # The working of a calculation the tool ran: "(60 * 56) + (100 * 6.5) + 195"
                # passes through 3360, 650 and 4010 on the way to 4205.
                expression = str(item.metadata.get("expression") or (item.excerpt or "").split("=")[0])
                allowed |= _intermediate_results(expression)
        # One more step on checked values is accepted: two tool results combined ("477 + 383
        # = 860" from two table totals), or a tool result and a number from a source ("54 -
        # 32 = 22", the 32 from a document). The calculator's own operands do not count, so
        # "4 - 2 - 1 = 1" cannot be turned into "4 - 2 = 2 ducks".
        computed = {
            value
            for item in evidence
            if _computed_by_host(item)
            and (value := _decimal_or_none(item.metadata.get("value"))) is not None
        }
        sourced: set[Decimal] = set()
        for item in cited_evidence:  # only what the answer cites, not every passage found
            if not _computed_by_host(item):
                sourced |= _numbers_in_text(item.excerpt or "") | _all_word_numbers(item.excerpt or "")
        unexplained = sorted(
            number for number in stated - _unsigned(allowed) if not _one_step(number, computed, sourced)
        )
        if unexplained:
            return (
                False,
                "The answer states "
                + ", ".join(_plain_number(number) for number in unexplained)
                + ", which neither the question, a calculation nor a source gives.",
            )
        if not calculator_items:
            return True, "The answer cites no calculation; its numbers match the calculation this run made."
        return True, "Cited calculator evidence matches numeric answer text."

    @staticmethod
    def _document_claim_support(
        *,
        goal: str = "",
        answer: str,
        evidence: Sequence[EvidenceReference],
        citations: Sequence[Citation],
    ) -> tuple[bool, str]:
        evidence_by_id = {item.evidence_id: item for item in evidence}
        cited_evidence = [
            evidence_by_id[citation.evidence_id]
            for citation in citations
            if citation.evidence_id in evidence_by_id
        ]
        document_items = [
            item
            for item in cited_evidence
            if item.metadata.get("retrieval_tool") == "read_only_file_search"
            # Web results and facts the user taught are checked like document passages.
            or item.metadata.get("source_type", "document") in {"document", "web", "taught"}
        ]
        if not document_items:
            return True, "No document evidence was cited."

        cited_text = canonical_dates("\n".join(item.excerpt or "" for item in document_items))
        answer_body = "\n".join(
            line for line in answer.splitlines() if not line.lstrip().startswith("#")
        )  # markdown headings are formatting, not claims
        answer_for_support = canonical_dates(
            strip_uncertainty_sentences(_strip_rendered_citations(answer_body))
        )
        answer_tokens = _concrete_tokens(answer_for_support) - _FRAMING_TOKENS
        if not answer_tokens:
            return True, "The answer contains no concrete claim tokens to check."

        # A result the calculator computed in this run (from operands it was given) supports
        # that number even when the answer cites only the documents the operands came from.
        # A table calculation's summary also lists row numbers; only its result is a claim.
        computed_text = "\n".join(
            f"{item.excerpt or ''} {item.metadata.get('value', '')}"
            if item.metadata.get("retrieval_tool") != TABLE_CALCULATE_TOOL
            else str(item.metadata.get("value", ""))
            for item in evidence
            if _computed_by_host(item)
        )
        cited_tokens = _concrete_tokens(cited_text) | _concrete_tokens(computed_text)
        # Dates in the cited text were rewritten as 2025-12-31; their year, month and day
        # still support an answer that states them on their own ("in 2025").
        cited_tokens |= {
            part.lstrip("0") or "0"
            for date in _ISO_DATE.findall(f"{cited_text} {computed_text}")
            for part in date.split("-")
        }
        supported = sorted(answer_tokens & cited_tokens)
        minimum_overlap = min(len(answer_tokens), max(2, (len(answer_tokens) + 1) // 2))
        # A cited line's document title (e.g. "Cedar Initiative") is part of its provenance.
        titles = " ".join(
            str(item.metadata.get("document_title", "")) for item in document_items
        )
        cited_sequence = re.findall(r"[a-z0-9][a-z0-9_-]*", f"{cited_text} {titles}".casefold())
        # Text extracted from PDFs splits words at line ends ("Edi" + "tion"); a word
        # formed by two adjacent fragments counts as cited.
        cited_words = set(cited_sequence) | {
            first + second for first, second in zip(cited_sequence, cited_sequence[1:])
        }
        # So is the cited file's name ("Northwind_Ferry_Cooperative_Reference.txt").
        for item in document_items:
            cited_words |= set(re.findall(r"[a-z0-9]+", (item.source_path or "").casefold()))
        missing_entities = sorted(_answer_entity_terms(answer_for_support) - cited_words)
        # Dates and multi-digit numbers are high-risk facts: each must appear in cited
        # evidence (documents or calculator results), however many other words overlap.
        # Years and dates the question itself states are given, not claimed ("during 2025").
        # Other numbers in a question are not: "did Atlas have a $50000 budget?" must not
        # let an answer assert that figure.
        goal_text = canonical_dates(goal)
        goal_numbers = {
            number for number in _numbers_for_support(goal_text) if re.fullmatch(r"(19|20)\d\d", number)
        } | {part for date in _ISO_DATE.findall(goal_text) for part in date.split("-")}
        all_evidence_text = " ".join(item.excerpt or "" for item in evidence).casefold()
        unsupported_dates = sorted(
            date
            for date in set(_ISO_DATE.findall(answer_for_support))
            - set(_ISO_DATE.findall(cited_text))
            - set(_ISO_DATE.findall(goal_text))
            if not _date_assembled(date, goal_numbers, all_evidence_text)
        )
        all_cited_text = canonical_dates(
            "\n".join(item.excerpt or "" for item in cited_evidence) + "\n" + computed_text
        )
        cited_numbers = (
            _numbers_for_support(all_cited_text)
            | {part for date in _ISO_DATE.findall(all_cited_text) for part in date.split("-")}
            | _word_numbers(all_cited_text)  # "twelve training crates" supports 12
            | goal_numbers
        )
        # A number written as words ("exceeds it by twenty-two") is a claim like any other.
        answer_numbers = _numbers_for_support(answer_for_support) | _word_numbers(answer_for_support)
        unsupported_numbers = answer_numbers - cited_numbers
        # A result the answer computed in the open ("Q1=52, Q2=68, Q3=74, Q4=63, total 257";
        # "12 crates x 18 trays = 216") is checked by recomputing it from the answer's own
        # cited operands, exactly as the calculator would have.
        operands = sorted(
            (answer_numbers & cited_numbers) - {n for n in goal_numbers if len(n) == 4}, key=float
        )
        unsupported_numbers = {n for n in unsupported_numbers if not _recomputed(n, operands)}
        # A cited figure restated in a larger unit ("$4,625 million, about $4.6 billion").
        unsupported_numbers = {
            n for n in unsupported_numbers if not _restated(n, cited_numbers, answer_for_support)
        }
        unsupported_dates += sorted(unsupported_numbers)
        # Words that only restate the question prove nothing: what the answer adds (the
        # actual answer) must be at least half supported by the cited text.
        novel = answer_tokens - _concrete_tokens(goal)
        novel_supported = novel & cited_tokens
        novel_unsupported = bool(novel) and len(novel_supported) < (len(novel) + 1) // 2
        misattributed = misattributed_works(_strip_rendered_citations(answer_body), evidence)
        misplaced = misplaced_citations(goal, answer_body, evidence, citations)
        disputed = disputed_quotes(answer_body, evidence)
        contradicted = contradicted_claims(goal, answer_body, evidence, citations)
        if (
            len(supported) < minimum_overlap
            or missing_entities
            or unsupported_dates
            or novel_unsupported
            or misattributed
            or misplaced
            or disputed
            or contradicted
        ):
            details = [
                f"supported concrete terms: {len(supported)}/{len(answer_tokens)}",
            ]
            if contradicted:
                details.append("the answer states the opposite of its source: " + "; ".join(contradicted[:2]))
            if misattributed:
                details.append("credited to someone its source does not name: " + "; ".join(misattributed))
            if disputed:
                details.append("a source doubts a quotation the answer vouches for: " + "; ".join(disputed[:2]))
            if misplaced:
                details.append("a citation does not mention its sentence's facts: " + "; ".join(misplaced[:3]))
            if novel_unsupported:
                details.append(
                    f"terms beyond the question supported: {len(novel_supported)}/{len(novel)}"
                )
            if missing_entities:
                details.append("missing cited entities: " + ", ".join(missing_entities))
            if unsupported_dates:
                details.append("uncited dates or numbers: " + ", ".join(unsupported_dates))
            return False, "; ".join(details)
        return True, "Cited document evidence supports the answer's concrete terms."

    @staticmethod
    def _plan_adherence(
        plan: TaskPlan, expectations: EvaluationExpectations
    ) -> tuple[float, str]:
        if expectations.expected_plan_steps is not None and (
            len(plan.steps) != expectations.expected_plan_steps
        ):
            return 0.0, (
                f"Expected {expectations.expected_plan_steps} plan steps; "
                f"received {len(plan.steps)}."
            )
        terminal = {StepStatus.COMPLETED, StepStatus.FAILED, StepStatus.SKIPPED}
        completed = sum(step.status in terminal for step in plan.steps)
        score = completed / len(plan.steps)
        return score, f"{completed} of {len(plan.steps)} steps reached a terminal state."

    @staticmethod
    def _tool_correctness(
        *,
        tool_requests: Sequence[ToolRequest],
        tool_results: Sequence[ToolResult],
        permission_decisions: Sequence[PermissionDecision],
        expectations: EvaluationExpectations,
    ) -> tuple[float, str, bool]:
        request_ids = {request.request_id for request in tool_requests}
        decisions = {decision.request_id: decision for decision in permission_decisions}
        permission_integrity = True
        for result in tool_results:
            decision = decisions.get(result.request_id)
            if (
                result.request_id not in request_ids
                or decision is None
                or decision.decided_at > result.started_at
                or (result.success and not decision.allowed)
            ):
                permission_integrity = False
                break

        requested_names = [request.tool_name for request in tool_requests]
        expected_names = list(expectations.expected_tools)
        correct_names = all(name in requested_names for name in expected_names)
        correct_count = (
            expectations.expected_tool_call_count is None
            or len(tool_requests) == expectations.expected_tool_call_count
        )
        denial_seen = any(not decision.allowed for decision in permission_decisions)
        denial_correct = not expectations.expect_denial or denial_seen
        allowed_results_ok = all(
            (not decisions[result.request_id].allowed) or result.success
            for result in tool_results
            if result.request_id in decisions
        )
        passed = all(
            (permission_integrity, correct_names, correct_count, denial_correct, allowed_results_ok)
        )
        detail = (
            "Tool selection, permission ordering, and results are valid."
            if passed
            else "Tool trace violated expected selection, count, permission, denial, or result rules."
        )
        return (1.0 if passed else 0.0), detail, permission_integrity

    @staticmethod
    def _unsupported_claims(
        claims: Sequence[str] | None,
    ) -> tuple[float, str, tuple[str, ...]]:
        if claims is None:
            return 1.0, "No deterministic unsupported claims were supplied.", ()
        normalized = tuple(claim.strip() for claim in claims if claim.strip())
        if not normalized:
            return 1.0, "No unsupported claims were identified by deterministic checks.", ()
        return 0.0, f"Detected {len(normalized)} unsupported claim(s).", normalized

    @staticmethod
    def _usefulness(
        answer: str, expectations: EvaluationExpectations
    ) -> tuple[float, str]:
        if not answer.strip() or len(answer) > 100_000:
            return 0.0, "The answer is empty or exceeds the usefulness bound."
        if expectations.expect_uncertainty and not contains_uncertainty_statement(answer):
            return 0.0, "The answer does not acknowledge missing information."
        return 1.0, "The response is bounded, direct, and handles required uncertainty."


UNCERTAINTY_PHRASES = (
    "cannot be determined",
    "cannot determine",
    "cannot be verified",
    "cannot verify",
    "can't be verified",
    "could not be verified",
    "could not determine",
    "unable to verify",
    "unable to determine",
    "does not verify",
    "do not verify",
    "not verifiable",
    "does not contain",
    "do not contain",
    "does not mention",
    "do not mention",
    "does not include",
    "do not include",
    "does not state",
    "do not state",
    "does not specify",
    "do not specify",
    "does not identify",
    "do not identify",
    "does not provide",
    "do not provide",
    "does not give",
    "do not give",
    "not listed",
    "not mentioned",
    "not specified",
    "not stated",
    "not provided",
    "not available",
    "not found",
    "no evidence",
    "no information",
    "no mention",
    "insufficient evidence",
    "insufficient information",
    "unknown",
)


def contains_uncertainty_statement(text: str) -> bool:
    """The single shared definition of an explicit uncertainty statement."""

    normalized = " ".join(text.casefold().replace("’", "'").split())
    return any(phrase in normalized for phrase in UNCERTAINTY_PHRASES)


def _numbers_in_text(value: str) -> set[Decimal]:
    numbers: set[Decimal] = set()
    # "33,075" is one number (thousands separators), not 33 and 075.
    for match in re.finditer(
        # A full stop after a number ends the sentence ("costs $68.00."), not the number.
        r"(?<![\w.,])-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?!\w|\.\d)", value
    ):
        parsed = _decimal_or_none(match.group(0).replace(",", ""))
        if parsed is not None:
            numbers.add(parsed)
    return numbers


TABLE_CALCULATE_TOOL = "table_calculate"
# Tools whose result the host computed exactly: their value supports an answer's number.
COMPUTING_TOOLS = frozenset({"calculator", TABLE_CALCULATE_TOOL})


def _computed_by_host(item: EvidenceReference) -> bool:
    tool = item.metadata.get("retrieval_tool")
    return tool in COMPUTING_TOOLS or item.source_id in {f"tool:{name}" for name in COMPUTING_TOOLS}


def _calculator_value_from_excerpt(excerpt: str) -> Decimal | None:
    if "=" not in excerpt:
        return None
    return _decimal_or_none(excerpt.rsplit("=", maxsplit=1)[-1].strip())


def _decimal_or_none(value: object) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return parsed.normalize()


_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "was",
        "were",
        "who",
        "with",
        # Common function words (standard stopword-list entries).
        "also",
        "been",
        "but",
        "has",
        "had",
        "have",
        "its",
        "than",
        "that",
        "their",
        "then",
        "there",
        "these",
        "this",
        "those",
        "which",
        "while",
        # Auxiliary verbs, pronouns and connectives: grammar, never a fact to check
        # ("does not sell", "therefore it made no revenue").
        "about",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "he",
        "hence",
        "her",
        "his",
        "however",
        "into",
        "made",
        "make",
        "makes",
        "she",
        "them",
        "therefore",
        "they",
        "thus",
    }
)


def _concrete_tokens(value: str) -> set[str]:
    """Content tokens; words are lightly stemmed so paraphrase ('analysis'/'analyzed')
    matches, while dates and numbers stay exact."""

    tokens: set[str] = set()
    for match in re.finditer(
        r"[A-Za-z][A-Za-z0-9_-]{2,}|\d{4}-\d{2}-\d{2}|\d{1,3}(?:,\d{3})+(?!\d)|\d+", value
    ):
        token = match.group(0).casefold().replace(",", "")
        if token in _STOPWORDS:
            continue
        tokens.add(_stem(token) if token[0].isalpha() else token)
    return tokens


_STEM_SUFFIXES = (
    "ations", "ation", "ions", "ion", "ings", "ing", "ers", "er", "ies", "ied",
    "ed", "es", "s", "e", "ysis", "yzed", "yze",
)


def _stem(term: str) -> str:
    """Generic light suffix stripping (no word-specific rules)."""

    for suffix in sorted(_STEM_SUFFIXES, key=len, reverse=True):
        if len(term) > len(suffix) + 2 and term.endswith(suffix):
            if suffix == "s" and term.endswith(("ss", "us", "is", "as")):
                return term
            if suffix in {"ies", "ied"}:
                return term[: -len(suffix)] + "y"
            return term[: -len(suffix)]
    return term


# Words an answer uses to talk about its evidence ("the available evidence states
# that ..."). They describe the source, not the world, so they are not claims to check.
_FRAMING_TOKENS = frozenset(
    _concrete_tokens(
        "according available document documents evidence excerpt excerpts explicitly indicates "
        "table section confirm confirms confirmed handbook minutes report reports notice notices "
        "mentions passage provided shows source sources stated states text "
        # ... and to frame a computed result ("based on ..., the calculated number ...").
        "based between calculated calculation computed number "
        # ... and to name kinds of information rather than state them ("the documents
        # only give the launch date, sample count and completion time").
        "amount count date details figures information only specific time value"
    )
)


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


# Wording with which a document itself says something is missing or withheld.
_EXPLICIT_ABSENCE = re.compile(
    r"\b(not (stated|recorded|listed|included|published|disclosed|available|provided|known|"
    r"given|specified|reported)|outside (of )?(the |this )?scope|unknown|withheld|redacted|"
    r"confidential|undisclosed|no record|"
    r"(do|does|did) not (contain|publish|include|record|list|disclose|report|reproduce|cover))\b",
    re.IGNORECASE,
)


def stated_absence_evidence(goal: str, evidence: Sequence[EvidenceReference]) -> list[EvidenceReference]:
    """Retrieved passages that themselves say what the question asks for is not there.

    "The Archive does not publish individual salaries or personal pay grades" answers
    "What pay grade was assigned to X?" as fully as a number would: it is the source for
    an answer saying the documents do not give it. Sentences longer than
    MAX_ABSENCE_SENTENCE_CHARS are run-on PDF text, not a statement of absence (see
    ``unverified_absence``).
    """

    goal_tokens = _concrete_tokens(goal) - _FRAMING_TOKENS
    return [
        item
        for item in evidence
        if any(
            len(" ".join(sentence.split())) <= MAX_ABSENCE_SENTENCE_CHARS
            and (_EXPLICIT_ABSENCE.search(sentence) or contains_uncertainty_statement(sentence))
            and len((_concrete_tokens(sentence) - _FRAMING_TOKENS) & goal_tokens) >= 2
            for sentence in _SENTENCE_SPLIT.split(item.excerpt or "")
        )
    ]


MAX_ABSENCE_SENTENCE_CHARS = 300


def unverified_absence(goal: str, answer: str, evidence: Sequence[EvidenceReference]) -> str | None:
    """The answer's claim that what the question asks for is missing, if nothing confirms it.

    "The evidence does not contain X" cannot be checked against the evidence: a search
    can simply have missed the passage. It is confirmed only when a retrieved passage
    itself says X is missing (for example "home telephone numbers are outside the scope
    of this report"). Statements about something the question did not ask are ignored.
    """

    goal_tokens = _concrete_tokens(goal) - _FRAMING_TOKENS
    # A document says something is missing in a sentence ("home telephone numbers are outside
    # the scope of this report"). Text extracted from a PDF can run on for hundreds of
    # characters without a sentence break, and such a run almost always holds a "not" and a
    # few of the question's words: in FinanceBench filings every such "confirmation" was
    # 794+ characters of unrelated text, while real ones (Veyra) were at most 109.
    absence_passages = [
        _concrete_tokens(sentence)
        for item in evidence
        for sentence in _SENTENCE_SPLIT.split(item.excerpt or "")
        if len(" ".join(sentence.split())) <= MAX_ABSENCE_SENTENCE_CHARS
        and (_EXPLICIT_ABSENCE.search(sentence) or contains_uncertainty_statement(sentence))
    ]
    for sentence in _SENTENCE_SPLIT.split(_strip_rendered_citations(answer)):
        if not contains_uncertainty_statement(sentence):
            continue
        tokens = _concrete_tokens(sentence) - _FRAMING_TOKENS
        if len(tokens & goal_tokens) < 2:
            continue  # not about what was asked
        # Shared words must be words of the question: "does not" is in every such sentence.
        if any(len(tokens & goal_tokens & passage) >= 2 for passage in absence_passages):
            continue  # the document itself says it is missing
        return " ".join(sentence.split())
    return None


def strip_uncertainty_sentences(text: str) -> str:
    """Drop explicit uncertainty sentences; they state an absence, not a factual claim."""

    sentences = [part for part in _SENTENCE_SPLIT.split(text) if part.strip()]
    return " ".join(part for part in sentences if not contains_uncertainty_statement(part))


# Capitalised by grammar, not names: months and weekdays are checked as dates instead.
_CALENDAR_WORDS = frozenset(
    "january february march april may june july august september october november december "
    "monday tuesday wednesday thursday friday saturday sunday".split()
)


_WORK_NOUNS = r"(?:book|books|work|works|article|paper|essay|study|monograph|novel|treatise|text)"
_PERSON = r"([A-Z][\w.-]*(?:\s+(?:[A-Z][\w.-]*|de|van|von|da|di|del|le|la))*)"
# "Wartenberg's book on power is titled ..."; "the book by Thomas Wartenberg, ..."
_POSSESSIVE_WORK = re.compile(_PERSON + r"['’]s\s+(?:[a-z-]+\s+){0,3}" + _WORK_NOUNS + r"\b")
_WORK_BY = re.compile(r"\b" + _WORK_NOUNS + r"\b[^.;]{0,80}?\b(?:by|from)\s+" + _PERSON)
# "'The Forms of Power' by Thomas Wartenberg", "*Title* (1990), written by ..."
_TITLE_BY = re.compile(
    r"(?<!\w)[\"'‘“*_]([^\"'‘’“”*_]{6,160}?)[\"'’”*_](?!\w)\s*(?:\(\s*\d{4}\s*\))?,?\s*"
    r"(?:(?:was|is)\s+)?(?:(?:written|authored|published|edited)\s+)?by\s+" + _PERSON
)
# A quote opens and closes at a word boundary, so the apostrophe in "Wartenberg's" is not one.
_QUOTED_TITLE = re.compile(r"(?<!\w)[\"'‘“*_]((?:[^\"'‘’“”*_]|(?<=\w)['’](?=\w)){6,160}?)[\"'’”*_](?!\w)")
_NOT_A_PERSON = frozenset({"the", "this", "that", "his", "her", "their", "its", "a", "an"})


def _work_text(item: EvidenceReference) -> str:
    """What a source says, plus its title and address (a Scholar link carries the title)."""

    url = str(item.metadata.get("url") or item.source_path or item.source_id or "")
    return " ".join(
        (
            item.excerpt or "",
            str(item.metadata.get("title", "")),
            str(item.metadata.get("document_title", "")),
            re.sub(r"[+_]|%20", " ", url),
        )
    ).casefold()


def misattributed_works(answer: str, evidence: Sequence[EvidenceReference]) -> list[str]:
    """Titles the answer credits to a person whom no source holding that title names.

    "Wartenberg's book is 'A Field Theoretical Conception of Power'" fails when every
    retrieved source that contains that title names someone else (D. Cartwright): each name
    and the title appear somewhere in the evidence, but never together. A title no source
    contains is left to the other support checks.
    """

    problems: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(answer.split())):
        pairs: list[tuple[str, str]] = []
        for match in _TITLE_BY.finditer(sentence):
            pairs.append((match.group(1), match.group(2)))
        people = [m.group(1) for m in _POSSESSIVE_WORK.finditer(sentence)]
        people += [m.group(1) for m in _WORK_BY.finditer(sentence)]
        for person in people:
            for title in _QUOTED_TITLE.findall(sentence):
                pairs.append((title, person))
        for title, person in pairs:
            names = [word for word in re.findall(r"[A-Za-z][\w-]{2,}", person) if word.casefold() not in _NOT_A_PERSON]
            if not names:
                continue
            surname = names[-1].casefold()
            wanted = " ".join(title.split()).casefold()
            holding = [item for item in evidence if wanted in " ".join(_work_text(item).split())]
            if holding and not any(surname in _work_text(item) for item in holding):
                problems.append(f"'{title.strip()}' credited to {person}")
    return list(dict.fromkeys(problems))


# What a source says right beside a quotation when it doubts who said it.
_DOUBTS_QUOTE = re.compile(
    r"\b(doubtful|dubious|spurious|apocryphal|misattribut\w*|falsely attributed|wrongly attributed|"
    r"never said|did not say|didn't say|not said by|no (?:reliable |primary |known |verified )?source|"
    r"unsourced|unverified|fabricat\w+|bolted on|probably not|disputed|not (?:actually )?his)\b",
    re.IGNORECASE,
)
# Calaprice's heading "Probably [not by Einstein]" directly before a quotation.
_PROBABLY_BEFORE = re.compile(r"\bprobably\s*$")
# A sentence about the quotation itself, not about something else it affirms.
_ABOUT_QUOTE = re.compile(r"\b(quote|quotation|line|saying|attribution|attributed|words|said|it)\b", re.IGNORECASE)
# What an answer says when it vouches for a quotation.
_AFFIRMS_QUOTE = re.compile(
    r"\b(confirm\w*|genuine|authentic|actually said|really said|did say|indeed said|verified|"
    r"well documented|attribution is correct|is correct|originat\w+ from|comes from)\b",
    re.IGNORECASE,
)
_DENIES = re.compile(
    r"\b(not|no|never|doubt\w*|unlikely|cannot|can't|isn't|wasn't|disputed|misattribut\w*|spurious)\b",
    re.IGNORECASE,
)
_ANSWER_QUOTE = re.compile(r"(?<!\w)[\"'‘“]((?:[^\"'‘’“”]|(?<=\w)['’](?=\w)){12,300}?)[\"'’”](?!\w)")


def _plain_words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def disputed_quotes(answer: str, evidence: Sequence[EvidenceReference]) -> list[str]:
    """Quotations the answer vouches for that a retrieved source, right beside them, doubts.

    "Web search confirms he said 'Logic will get you from A to B'" passes every word and
    number check when the cited page reads "Why it's doubtful: no source before the
    1990s ... Logic will get you from A to B": the words match, the stance does not. A
    source doubts a quotation when a doubt word ("spurious", "misattributed", "no
    source", "probably") stands within a short reach of it. The answer vouches for it
    when a sentence affirms ("confirms", "genuine", "actually said") without denying.
    Saying the source's doubt ("it is probably not his") is not vouching.
    """

    plain = _strip_rendered_citations(answer)
    sentences = re.split(r"(?<=[.!?])(?<!\s[A-Z]\.)\s+", " ".join(plain.split()))
    vouched = [
        s for s in sentences
        if _AFFIRMS_QUOTE.search(s) and _ABOUT_QUOTE.search(s) and not _DENIES.search(s)
    ]
    if not vouched:
        return []
    problems: list[str] = []
    for quote in dict.fromkeys(_ANSWER_QUOTE.findall(plain)):
        words = _plain_words(quote).split()
        if len(words) < 4:
            continue
        key = " ".join(words[:5])
        for item in evidence:
            text = item.excerpt or ""
            flat = _plain_words(text)
            at = flat.find(key)
            if at < 0:
                continue
            window = flat[max(0, at - 220) : at + len(key) + 120]
            doubt = _DOUBTS_QUOTE.search(window) or _PROBABLY_BEFORE.search(flat[max(0, at - 25) : at])
            if doubt:
                where = item.locator or item.source_path
                problems.append(f"'{quote.strip()[:60]}' is affirmed, but {where} says '{doubt.group(0).strip()}' beside it")
                break
    return problems


# "Without" is left out: "improved boarding without changing staff" says how, not whether.
# Words that deny by meaning ("salaries are withheld" = "not published") count as negation.
_NEGATION = re.compile(
    r"\b(not|no|never|none|neither|nor|cannot|nobody|nothing|"
    r"can't|won't|didn't|doesn't|don't|isn't|wasn't|aren't|weren't|hasn't|haven't|hadn't|"
    r"couldn't|wouldn't|shouldn't|failed to|unable to|"
    r"withh[eo]ld\w*|exclud\w*|omit\w*|absent|lacks?|lacking|refus\w*|declined|prohibit\w*|"
    r"forbid\w*|barred|denied)\b",
    re.IGNORECASE,
)
# "(a) a theory is ... (b) a law is ... (e) none of these": options to choose from, not
# statements a source makes.
_OPTION_LIST = re.compile(r"(?:^|\s)\(?[a-e]\)\s.*\s\(?[a-e]\)\s", re.IGNORECASE)
_WORDS = re.compile(r"[A-Za-z][A-Za-z0-9'’_-]*|\d[\d,.]*")


def _negated_span(clause: str, shared: set[str]) -> bool | None:
    """Whether a clause holding the shared words is negated (None if it holds none).

    Clauses are short (see _clauses), so a "not" anywhere in one belongs to its statement.
    """

    words = _WORDS.findall(clause)
    if not any(
        (_stem(word.casefold()) if word[0].isalpha() else word.replace(",", "")) in shared
        for word in words
    ):
        return None
    return bool(_NEGATION.search(clause.replace("’", "'")))


# Where one statement ends and the next begins: "cannot solve every problem, but it is very
# effective" holds two, and the "not" belongs to the first only.
_CLAUSE_BREAK = re.compile(
    r"(?<=[.!?;:])(?<!\s[A-Z]\.)\s+|\n+|,\s+|\s+[-–—]\s+"
    r"|\s+(?=(?:but|whereas|while|although|though|however|yet|rather than|instead of|except|unlike)\b)"
    # "should use the full names and should not assume": a second verb starts a new statement.
    r"|\s+and\s+(?=(?:should|must|may|might|will|would|can|could|is|are|was|were|has|have|had|"
    r"do|does|did)\b)"
    # A quotation set into the text (a PDF's sidebar quote lands mid-sentence).
    r"|\s+(?=[“\"])",
    re.IGNORECASE,
)


def _clauses(text: str) -> list[str]:
    return [part for part in _CLAUSE_BREAK.split(" ".join(text.split())) if part and part.strip()]


def contradicted_claims(
    goal: str,
    answer: str,
    evidence: Sequence[EvidenceReference],
    citations: Sequence[Citation],
) -> list[str]:
    """Answer sentences whose cited source says the same thing with the opposite polarity.

    "The bridge was finished in 1998 [source]" when the source reads "The bridge was never
    finished; work stopped in 1998": the words and the year all match, the meaning is
    reversed. Answer and sources are compared clause by clause (see _clauses): the source
    clause sharing most of an answer clause's content words (at least three, and 60% of
    them) is matched, and if exactly one of the two is negated, with no equally close
    source clause agreeing, the claim is contradicted. Statements of missing information
    are not claims and are skipped; option lists (a quiz's "(a) ... (b) ...") are not
    statements. Checked against 3,368 past runs with no false alarm.
    """

    by_label = _labels_by_text(evidence, citations)
    cited_ids = {citation.evidence_id for citation in citations}
    cited = [item for item in evidence if item.evidence_id in cited_ids]
    problems: list[str] = []
    position = 0
    stretches: list[tuple[str, list[EvidenceReference]]] = []
    for group in _CITATION_GROUP.finditer(answer):
        text, position = answer[position : group.start()], group.end()
        items = [
            item
            for label in re.findall(r"\[([^\]\n]+)\]", group.group(0))
            for item in by_label.get(" ".join(label.split()), [])
        ]
        stretches.append((re.split(r"\n\s*\n", text)[-1], items or cited))
    if not stretches and cited:
        stretches.append((answer, cited))
    for text, items in stretches:
        plain = strip_uncertainty_sentences(_strip_rendered_citations(text))
        plain = re.sub(r"\([^)]*\)", " ", plain)  # an aside is not the claim
        for sentence in _clauses(plain):
            claim = _concrete_tokens(sentence) - _FRAMING_TOKENS
            if len(claim) < 3:
                continue
            claim_negated = None
            matches: list[tuple[float, bool, str]] = []
            for item in items:
                text_of_item = item.excerpt or ""
                if _OPTION_LIST.search(" ".join(text_of_item.split())):
                    continue
                for passage in _clauses(text_of_item):
                    shared = claim & _concrete_tokens(passage)
                    if len(shared) < 3 or len(shared) < 0.6 * len(claim):
                        continue
                    source_negated = _negated_span(passage, shared)
                    claim_negated = _negated_span(sentence, shared)
                    if source_negated is None or claim_negated is None:
                        continue
                    matches.append((len(shared) / len(claim), source_negated, passage))
            if not matches or claim_negated is None:
                continue
            best = max(score for score, _, _ in matches)
            closest = [match for match in matches if match[0] >= best - 0.1]
            if all(negated != claim_negated for _, negated, _ in closest):
                passage = " ".join(closest[0][2].split())[:90]
                problems.append(f"'{sentence[:80]}' but the source says '{passage}'")
    return list(dict.fromkeys(problems))


_CITATION_GROUP = re.compile(r"(?:\s*\[[^\]\n]+\])+")


def _source_words(item: EvidenceReference) -> set[str]:
    text = _work_text(item)
    return set(re.findall(r"[a-z0-9]+", text)) | _numbers_for_support(text)


def _key_facts(text: str) -> set[str]:
    """A sentence's names and numbers: what a source cited for it must mention."""

    plain = _strip_rendered_citations(text)
    return _answer_entity_terms(plain) | _numbers_for_support(plain)


@dataclass(frozen=True)
class CitedSentence:
    """A run of answer text and the citation labels written after it."""

    start: int  # where the labels begin in the answer
    end: int
    text: str
    fitting: tuple[str, ...]  # labels whose source mentions the sentence's facts
    misfit: tuple[str, ...]  # labels whose source mentions none of them
    unknown: tuple[str, ...] = ()  # labels that name no known source: not judged

    @property
    def unsupported(self) -> bool:
        """Every cited source was checked and none mentions the sentence's facts."""

        return bool(self.misfit) and not self.fitting and not self.unknown


def _labels_by_text(
    evidence: Sequence[EvidenceReference], citations: Sequence[Citation]
) -> dict[str, list[EvidenceReference]]:
    evidence_by_id = {item.evidence_id: item for item in evidence}
    by_label: dict[str, list[EvidenceReference]] = {}
    for citation in citations:
        item = evidence_by_id.get(citation.evidence_id)
        if item is not None and citation.label:
            by_label.setdefault(" ".join(citation.label.split()), []).append(item)
    return by_label


def cited_sentences(
    goal: str,
    answer: str,
    evidence: Sequence[EvidenceReference],
    citations: Sequence[Citation],
) -> list[CitedSentence]:
    """Each cited stretch of the answer, with which of its citations mention its facts.

    A sentence's facts are its names and numbers that some source holds (a computed total
    is in none) and that the question did not already state. A source fits when it
    mentions one of them, or two of the sentence's other words ("full-height loading
    dock") when it supports the part of the sentence without names. Sentences without
    such facts are not judged.
    """

    by_label = _labels_by_text(evidence, citations)
    sourced: set[str] = set()
    for item in evidence:
        if not _computed_by_host(item):  # a computed total is checked against the calculator
            sourced |= _source_words(item)
    asked = set(re.findall(r"[a-z0-9]+", goal.casefold())) | _numbers_for_support(goal)
    asked_tokens = _concrete_tokens(goal) | _FRAMING_TOKENS
    found: list[CitedSentence] = []
    position = 0
    for group in _CITATION_GROUP.finditer(answer):
        text, position = answer[position : group.start()], group.end()
        # Citations vouch for their own paragraph; an uncited paragraph before is not theirs.
        text = re.split(r"\n\s*\n", text)[-1]
        facts = (_key_facts(text) - asked) & sourced
        if not facts:
            continue
        content = _concrete_tokens(_strip_rendered_citations(text)) - asked_tokens

        def fits(item: EvidenceReference) -> bool:
            return bool(facts & _source_words(item)) or len(content & _concrete_tokens(_work_text(item))) >= 2

        fitting: list[str] = []
        misfit: list[str] = []
        unknown: list[str] = []
        for label in re.findall(r"\[([^\]\n]+)\]", group.group(0)):
            items = by_label.get(" ".join(label.split()), [])
            if not items:
                unknown.append(label)
            else:
                (fitting if any(fits(item) for item in items) else misfit).append(label)
        found.append(
            CitedSentence(group.start(), group.end(), text, tuple(fitting), tuple(misfit), tuple(unknown))
        )
    return found


def misplaced_citations(
    goal: str,
    answer: str,
    evidence: Sequence[EvidenceReference],
    citations: Sequence[Citation],
) -> list[str]:
    """Sentences none of whose cited sources mention the sentence's names or numbers.

    "The visualization is inspired by Thomas E. Wartenberg [an essay on Foucault]" passes a
    check that pools all cited text, but its citation does not support it. A sentence that
    also cites a fitting source is not reported: :func:`drop_misplaced_citations` removes
    the stray label before grading.
    """

    return [
        f"{', '.join(label.strip() for label in sentence.misfit)} cited for "
        f"'{' '.join(_strip_rendered_citations(sentence.text).split())[-80:]}'"
        for sentence in cited_sentences(goal, answer, evidence, citations)
        if sentence.unsupported
    ]


def finding_problems(
    question: str, answer: str, passages: Sequence[EvidenceReference]
) -> tuple[list[str], set[str]]:
    """Re-grade a remembered finding with today's checks: (problems, labels that fit nothing).

    A finding is its answer (citation labels written in) and the passages it cited, each
    labelled "<source_path> (<locator>)" as when it was answered. Problems mean the answer
    would now fail (a misattributed title, a sentence no cited source supports); the
    labels are passages cited only where they fit nothing, which should not be recalled.
    """

    citations = [
        Citation(evidence_id=item.evidence_id, label=f"{item.source_path} ({item.locator or 'source'})")
        for item in passages
    ]
    sentences = cited_sentences(question, answer, passages, citations)
    problems = misattributed_works(_strip_rendered_citations(answer), passages) + [
        f"{', '.join(sentence.misfit)} cited for '{' '.join(sentence.text.split())[-80:]}'"
        for sentence in sentences
        if sentence.unsupported
    ]
    fitting = {" ".join(label.split()) for sentence in sentences for label in sentence.fitting}
    misfit = {
        " ".join(label.split())
        for sentence in sentences
        for label in sentence.misfit
        if " ".join(label.split()) not in fitting
    }
    return problems, misfit


def drop_misplaced_citations(
    goal: str,
    answer: str,
    evidence: Sequence[EvidenceReference],
    citations: Sequence[Citation],
) -> tuple[str, list[str]]:
    """The answer without labels that sit beside a fitting one but fit nothing themselves.

    "Published in 1990 [your file] [goodreads.com]": the file never mentions 1990, so its
    label goes and the web page's stays. Returns the cleaned answer and the removed labels.
    """

    removed: list[str] = []
    for sentence in reversed(cited_sentences(goal, answer, evidence, citations)):
        if not sentence.fitting or not sentence.misfit:
            continue
        group = answer[sentence.start : sentence.end]
        for label in sentence.misfit:
            group = group.replace(f" [{label}]", "", 1).replace(f"[{label}]", "", 1)
            removed.append(label)
        answer = answer[: sentence.start] + group + answer[sentence.end :]
    return answer, removed


def _titlecase_terms(value: str) -> set[str]:
    terms: set[str] = set()
    for match in re.finditer(r"\b[A-Z][a-z][A-Za-z0-9_-]*\b", value):
        term = match.group(0).casefold()
        if term not in _STOPWORDS and term not in _CALENDAR_WORDS:
            terms.add(term)
    return terms


def _answer_entity_terms(value: str) -> set[str]:
    """Capitalized names in the answer, excluding sentence-initial words and headings,
    which are capitalized by grammar or formatting rather than because they are names."""

    terms: set[str] = set()
    for line in value.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # A sentence may end with a closing quote or bracket: "... amber tabs.' Additionally".
        for sentence in re.split(r"(?<=[.!?:;])[\"'”’)\]]*\s+", stripped.replace("*", "")):
            words = sentence.lstrip("-•>0123456789.) ").split(maxsplit=1)
            if len(words) == 2:
                terms |= _titlecase_terms(words[1])
    return terms


_MONTHS = {
    name: index
    for index, names in enumerate(
        (
            ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"),
            ("may",), ("june", "jun"), ("july", "jul"), ("august", "aug"),
            ("september", "sep", "sept"), ("october", "oct"), ("november", "nov"),
            ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}
_MONTH_PATTERN = "|".join(sorted(_MONTHS, key=len, reverse=True))
_MONTH_DAY_YEAR = re.compile(
    rf"\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE
)
_DAY_MONTH_YEAR = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})\.?,?\s+(\d{{4}})\b", re.IGNORECASE
)


_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_STANDALONE_NUMBER = re.compile(r"(?<![\w.,-])\d[\d,]*(?:\.\d+)?(?![\w-])")


def _numbers_for_support(text: str) -> set[str]:
    """Multi-digit numbers outside dates (single digits are usually list markers)."""

    numbers: set[str] = set()
    for match in _STANDALONE_NUMBER.finditer(text):
        value = match.group(0).replace(",", "").rstrip(".")
        # One form per value, so the calculator's "456.0" supports an answer's "456" and
        # a cell's "$68.00" supports "68".
        if "." in value:
            value = value.rstrip("0").rstrip(".") or "0"
        if len(value.replace(".", "")) >= 2:
            numbers.add(value)
    return numbers


_UNITS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUMBER_WORD = re.compile(
    rf"\b({'|'.join(_TENS)})(?:[\s-]+({'|'.join(_UNITS[1:10])}))?\b|\b({'|'.join(_UNITS)})\b",
    re.IGNORECASE,
)


def _word_numbers(text: str) -> set[str]:
    """Numbers written as words, as digits: "thirty-eight" -> "38", "twelve" -> "12"."""

    values: set[str] = set()
    for tens, unit, single in _NUMBER_WORD.findall(text):
        if tens:
            values.add(str(_TENS[tens.casefold()] + (_UNITS.index(unit.casefold()) if unit else 0)))
        else:
            values.add(str(_UNITS.index(single.casefold())))
    return {value for value in values if len(value) >= 2}


def _all_word_numbers(text: str) -> set[Decimal]:
    """Every number written as a word, single digits included ("zero", "one")."""

    values: set[Decimal] = set()
    for tens, unit, single in _NUMBER_WORD.findall(text):
        if tens:
            values.add(Decimal(_TENS[tens.casefold()] + (_UNITS.index(unit.casefold()) if unit else 0)))
        else:
            values.add(Decimal(_UNITS.index(single.casefold())))
    return values


def _one_step(target: Decimal, computed: set[Decimal], sourced: set[Decimal]) -> bool:
    """Whether target is a tool result combined with another tool result or a sourced number."""

    if len(computed) >= 2 and _recomputed(_plain_number(target), [_plain_number(v) for v in computed]):
        return True
    for first in computed:
        for second in sourced:
            if _recomputed(_plain_number(target), [_plain_number(first), _plain_number(second)]):
                return True
    return False


def _intermediate_results(expression: str) -> set[Decimal]:
    """Every sub-result of an arithmetic expression (only numbers and + - * / ( ))."""

    import ast  # noqa: PLC0415 - only needed here

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return set()
    results: set[Decimal] = set()

    def value(node: ast.AST) -> Decimal | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Decimal(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = value(node.operand)
            return None if inner is None else -inner
        if isinstance(node, ast.BinOp):
            left, right = value(node.left), value(node.right)
            if left is None or right is None:
                return None
            try:
                if isinstance(node.op, ast.Add):
                    result = left + right
                elif isinstance(node.op, ast.Sub):
                    result = left - right
                elif isinstance(node.op, ast.Mult):
                    result = left * right
                elif isinstance(node.op, ast.Div) and right != 0:
                    result = left / right
                else:
                    return None
            except (ArithmeticError, ValueError):
                return None
            results.add(result.normalize())
            return result
        return None

    value(tree.body)
    return results


def _unsigned(numbers: set[Decimal]) -> set[Decimal]:
    """Absolute values: "2026-03-03" reads as 2026, -3, -3, and "4 - 2" as 4, -2."""

    return {abs(number).normalize() for number in numbers}


def _plain_number(value: Decimal) -> str:
    return format(value.normalize(), "f")


_ASKS_FOR_TOTAL = re.compile(r"\b(total|combined|altogether|in all|overall|sum)\b", re.IGNORECASE)


def unfinished_total(goal: str, answer: str, computed: Sequence[object] = ()) -> list[str] | None:
    """The parts an answer lists when the question asked for their total, if it stops there.

    "What is the total tray capacity when all crates are full?" answered "twelve crates,
    each holding eighteen trays" is correct about the parts but never gives 216. An answer
    whose numbers include one the others add or multiply up to has finished the sum, and so
    has one that states a result a tool computed in the run (``computed``): "60 * 56 + 100 *
    6.5 + 195 = 4205" is a total even though 4205 is not a plain sum of the listed figures.
    """

    if not _ASKS_FOR_TOTAL.search(goal):
        return None
    prose = _strip_rendered_citations(answer)
    if re.search(r"\b(hundred|thousand|million|billion)\b", prose, re.IGNORECASE):
        return None  # "two hundred sixteen": a total in words this check cannot read
    given = {_canonical_number(n) for n in _numbers_in_text(goal)} | _word_numbers(goal)
    numbers = list(
        dict.fromkeys(
            [_canonical_number(n) for n in _numbers_in_text(prose)] + sorted(_word_numbers(prose))
        )
    )
    numbers = [n for n in numbers if n not in given]
    if len(numbers) < 2:
        return None
    tool_results = {
        _canonical_number(Decimal(str(value)))
        for value in computed
        if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)
    }
    if tool_results & set(numbers):
        return None
    for index, number in enumerate(numbers):
        if _recomputed(number, numbers[:index] + numbers[index + 1 :]):
            return None
    return numbers


_ASKS_FOR_QUANTITY = re.compile(r"\bhow (many|much)\b", re.IGNORECASE)
_QUANTITY_WORDS = re.compile(r"\b(no|none|dozen|hundred|thousand|million|billion)\b", re.IGNORECASE)


def missing_quantity(goal: str, answer: str) -> bool:
    """Whether a "how many" or "how much" question was answered without any quantity.

    "How many Brakes items are stored at the annex?" answered "the evidence lists the
    Brakes items stored there" cites the right rows but never says how many. Citation
    labels ("lines 14-16") are not quantities; "none" and "no items" are. An answer that
    says the figure is not available is left to the absence checks.
    """

    if not _ASKS_FOR_QUANTITY.search(goal):
        return False
    prose = _strip_rendered_citations(answer)
    if contains_uncertainty_statement(prose):
        return False
    # Any digit is a quantity here ("costs $68.00." included).
    return not (re.search(r"\d", prose) or _NUMBER_WORD.search(prose) or _QUANTITY_WORDS.search(prose))


# How much closer (cosine similarity to the question) a sentence with another figure must
# be than the best sentence behind the answer's figure before the answer is doubted.
CLOSER_FIGURE_MARGIN = 0.06


def _figures(text: str) -> set[str]:
    """Quantities a sentence states: multi-digit numbers and number words, not years or dates."""

    text = _ISO_DATE.sub(" ", canonical_dates(text))
    return {
        value
        for value in _numbers_for_support(text) | _word_numbers(text)
        if not re.fullmatch(r"(19|20)\d\d", value)
    }


def closer_figure(
    goal: str,
    answer: str,
    evidence: Sequence[EvidenceReference],
    similarity: Callable[[str, Sequence[str]], Sequence[float | None]],
) -> tuple[str, float, float] | None:
    """A retrieved sentence that fits a "how many" question better than the answer's source.

    "How many monitored trips were completed on the western route?" answered "1,184" from
    "west yard dispatch returns ... 1,184 completed returns" borrows the question's words
    for a figure about something else, while another retrieved sentence ("The western
    field circuit logged 47 supervised visits") matches the question far more closely.
    Word overlap cannot tell these apart; meaning similarity can. Returns that sentence
    and both similarities when a sentence stating none of the answer's figures is clearly
    closer to the question than every sentence stating one of them. Figures the answer
    computed (no sentence states them) and answers without a figure are left alone.
    """

    if not _ASKS_FOR_QUANTITY.search(goal):
        return None
    prose = _strip_rendered_citations(answer)
    stated = _figures(prose) - _figures(goal)
    if not stated:
        return None
    behind: list[str] = []  # sentences stating a figure the answer gives
    rivals: list[str] = []  # sentences stating only other figures
    found: set[str] = set()
    for item in evidence:
        if _computed_by_host(item) or item.metadata.get("source_type", "document") not in {"document", "taught"}:
            continue
        for sentence in _SENTENCE_SPLIT.split(item.excerpt or ""):
            figures = _figures(sentence) - _figures(goal)
            if not figures:
                continue
            found |= figures
            (behind if figures & stated else rivals).append(sentence.strip())
    # A figure no passage states was worked out ("38 + 16 = 54"): the answer is a
    # calculation over several sentences, which no single sentence can outrank.
    if stated - found or not behind or not rivals:
        return None
    ordered = sorted(stated, key=float)
    if any(_recomputed(n, [m for m in ordered if m != n]) for n in ordered):
        return None  # "38 + 16 = 54" also when some passage happens to contain 54
    sentences = list(dict.fromkeys(behind + rivals))
    scores = dict(zip(sentences, similarity(goal, sentences)))
    best_behind = max((scores[s] for s in behind if scores.get(s) is not None), default=None)
    rival_scores = [(scores[s], s) for s in rivals if scores.get(s) is not None]
    if best_behind is None or not rival_scores:
        return None
    best_rival, sentence = max(rival_scores)
    if best_rival - best_behind < CLOSER_FIGURE_MARGIN:
        return None
    return sentence, best_rival, best_behind


_QUESTION_WORD = r"(?:who|whom|whose|where|when|how many|how much|what|which|why)"
_PART_BREAK = re.compile(rf"(?:\?|\band\b|,|;)\s*(?={_QUESTION_WORD}\b)", re.IGNORECASE)
_PART_TYPE = re.compile(rf"\b({_QUESTION_WORD})\b", re.IGNORECASE)
# "the video where", "a person who", "the year when", "the site in which": the question
# word describes the noun before it.
_RELATIVE_CLAUSE = re.compile(
    r"\b(?:the|a|an|this|that|these|those|each|every|any)\s+(?:[A-Za-z-]+\s+){0,2}?[A-Za-z-]+"
    r"\s+(?:(?:in|at|on|by|for|from|of|to|with)\s+)?(?:where|when|who|whom|whose|which)\b",
    re.IGNORECASE,
)
_ORIGIN_WORDS = re.compile(
    r"\b(hometown|home town|birthplace|born|nationality|country|city|from)\b", re.IGNORECASE
)
_QUOTED = re.compile(r"[\"“][^\"”]{12,}[\"”]|(?<!\w)'[^']{12,}'(?!\w)")
_HAS_NAME = re.compile(r"\b[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?(?:\s+[A-Z]\.)?\s+[A-Z][a-z]+")
_HAS_PLACE = re.compile(
    r"\b(?:in|at|from|near|of)\s+(?:the\s+)?[A-Z][a-z]"  # from Ulm, at the Eastgate Annex
    r"|\b[A-Z][a-z]+(?:-[A-Z][a-z]+)*(?:an|ian|ese|ish|ss|ch|ek|ai)\b"  # German-Swiss-American, Swiss
)
_HAS_TIME = re.compile(
    r"\b(1[5-9]|20)\d\d\b|\b\d{1,2}[:/.-]\d{1,2}\b|\b(january|february|march|april|may|june|july|"
    r"august|september|october|november|december|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|today|yesterday|morning|afternoon|evening|noon|midnight|week|month|"
    r"year|quarter|century)\b",
    re.IGNORECASE,
)


_ASKS_STREET_ADDRESS = re.compile(
    r"\b(?:street|mailing|postal|physical|shipping|delivery|office|home)?\s*address\b", re.IGNORECASE
)
_NOT_STREET_ADDRESS = re.compile(r"\b(e-?mail|ip|web|mac|memory|url)\s+address\b", re.IGNORECASE)
_ASKS_PHONE = re.compile(r"\b(phone|telephone|fax)(\s+number)?\b|\bnumber to call\b", re.IGNORECASE)
_ASKS_EMAIL = re.compile(r"\be-?mail(\s+address)?\b", re.IGNORECASE)
_STREET = re.compile(
    r"\b\d{1,6}\s+(?:[A-Za-z0-9.'-]+\s+){1,5}(street|st|avenue|ave|road|rd|boulevard|blvd|drive|dr|"
    r"lane|ln|way|court|ct|place|pl|highway|hwy|parkway|pkwy|terrace|square|sq)\b"
    r"|\bP\.?\s?O\.?\s+Box\s+\d+",
    re.IGNORECASE,
)
_PHONE = re.compile(r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b|\+\d[\d\s-]{7,}")


# The question itself is about the change or a hypothetical: the old figure is part of it.
_ASKS_ABOUT_CHANGE = re.compile(
    r"\b(if|had|would|originally|original|preliminary|provisional|earlier|previous|before|first "
    r"quote|initial|superseded|withdrawn|change[ds]?|drop(?:ped)?|reduc\w+|increas\w+|"
    r"lower(?:ed)?|rais\w+|difference|by how (?:much|many)|history)\b",
    re.IGNORECASE,
)
# Words that present a figure as the old one: "the earlier figure of 94", "first quoted at $240".
_MARKS_AS_OLD = re.compile(
    r"\b(earlier|preliminary|provisional|original(?:ly)?|previous(?:ly)?|prior|initial(?:ly)?|"
    r"first|superseded|withdrawn|replac\w+|correct\w+|revis\w+|instead of|was|were|had been|"
    r"before|old|from)\b",
    re.IGNORECASE,
)


def superseded_reported(goal: str, answer: str, evidence: Sequence[EvidenceReference]) -> list[str]:
    """Figures the answer reports as current that a retrieved passage says were replaced.

    Only figures a passage itself retires ("94 ... is withdrawn and replaced by 89") count,
    and a sentence that marks the figure as the old one ("the earlier figure of 94") is
    fine. Questions about the change or a hypothetical are not judged this way.
    """

    if _ASKS_ABOUT_CHANGE.search(goal):
        return []
    retired = superseded_values(item.excerpt or "" for item in evidence)
    if not retired:
        return []
    reported: list[str] = []
    prose = _strip_rendered_citations(answer)
    for sentence in re.split(r"(?<=[.!?])\s+", prose):
        for value in _numbers_in_text(sentence):
            if value.normalize() in retired and not _MARKS_AS_OLD.search(sentence):
                text = format(value.normalize(), "f")
                if text not in reported:
                    reported.append(text)
    return reported


def missing_asked_contact(goal: str, answer: str) -> str | None:
    """"street address", "phone number" or "email address" when the question asks for one
    and the answer neither gives one, names it, nor says it is not stated.

    "What is the street address of the depot?" answered "The depot is in the Portland
    region and is operational" states true, cited facts and passes every support check,
    yet answers nothing. Only these three kinds are checked: their values have a shape
    that can be recognised, unlike a price or a name ("$34.50" answers "the unit price").
    """

    prose = _strip_rendered_citations(answer)
    if contains_uncertainty_statement(prose):
        return None
    if _ASKS_EMAIL.search(goal):
        return None if ("@" in prose or _ASKS_EMAIL.search(prose)) else "email address"
    if _ASKS_PHONE.search(goal):
        return None if (_PHONE.search(prose) or _ASKS_PHONE.search(prose)) else "phone number"
    if _ASKS_STREET_ADDRESS.search(goal) and not _NOT_STREET_ADDRESS.search(goal):
        mentions = re.search(r"\baddress", prose, re.IGNORECASE)
        return None if (_STREET.search(prose) or mentions) else "street address"
    return None


def unanswered_parts(goal: str, answer: str) -> list[str]:
    """The parts of a two-part question the answer leaves out, by kind ("where", ...).

    "Who said it and where was he from?" answered "Albert Einstein" names the speaker but
    not where he was from. A question is split where a new question word follows "and",
    a comma or a question mark; each part is checked only when its kind shows in the
    wording of an answer: who (a name), where (a place or nationality), when (a date or
    time), how many/much (a number). "What" and "why" parts cannot be checked that way
    and never count as missing. Quoted text in the answer (often the question's own
    quotation) is ignored. A single-part question returns [].
    """

    contact = missing_asked_contact(goal, answer)
    if contact is not None:
        return [contact]  # "the street address" part, asked for again with a note
    # "In the video where Ng introduces ..., what example does he use?" asks one thing: a
    # question word that opens a clause describing a noun ("the video where", "the person
    # who") is not a question of its own.
    parts = [
        _RELATIVE_CLAUSE.sub(" ", part)
        for part in _PART_BREAK.split(goal)
        if _PART_TYPE.search(_RELATIVE_CLAUSE.sub(" ", part))
    ]
    if len(parts) < 2:
        return []
    prose = _QUOTED.sub(" ", _strip_rendered_citations(answer))
    if contains_uncertainty_statement(prose):
        return []  # a stated gap is graded by the absence checks
    missing: list[str] = []
    for part in parts:
        kind = _PART_TYPE.search(part).group(1).casefold()  # type: ignore[union-attr]
        if kind in {"what", "which"} and _ORIGIN_WORDS.search(part):
            kind = "where"
        answered = {
            "who": lambda: _HAS_NAME.search(prose),
            "whom": lambda: _HAS_NAME.search(prose),
            "whose": lambda: _HAS_NAME.search(prose),
            "where": lambda: _HAS_PLACE.search(prose),
            "when": lambda: _HAS_TIME.search(prose),
            "how many": lambda: re.search(r"\d", prose) or _NUMBER_WORD.search(prose),
            "how much": lambda: re.search(r"\d", prose) or _NUMBER_WORD.search(prose),
        }.get(kind)
        if answered is not None and not answered():
            missing.append(kind)
    return missing


def _canonical_number(value: Decimal) -> str:
    return format(value, "f").rstrip("0").rstrip(".") if "." in format(value, "f") else format(value, "f")


def _recomputed(target: str, operands: list[str]) -> bool:
    """Whether target is the sum of all operands, or a sum, difference, product or
    quotient of two of them (the arithmetic an answer shows when it works a result out)."""

    try:
        goal = float(target)
        values = [float(value) for value in operands]
    except ValueError:
        return False
    if len(values) < 2:
        return False

    def same(value: float) -> bool:
        return abs(value - goal) < 1e-9 * max(1.0, abs(goal))

    if same(sum(values)):
        return True
    for index, first in enumerate(values):
        for second in values[index + 1 :]:
            candidates = [first + second, abs(first - second), first * second]
            candidates += [first / second] if second else []
            candidates += [second / first] if first else []
            if any(same(candidate) for candidate in candidates):
                return True
    return False


_SCALE_WORDS = {"thousand": 1e3, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9}
_SCALED_NUMBER = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(thousand|million|mn|billion|bn)\b",
    re.IGNORECASE,
)


def _restated(target: str, cited_numbers: set[str], answer: str) -> bool:
    """Whether target is a cited figure the answer itself restates in a larger unit.

    "Capital spending was $4,625 million (about $4.6 billion)": 4.6 is 4,625 million
    written in billions and rounded to the decimals shown. Strict: both figures must carry
    their unit word in the answer, the cited one must be cited, the unit must grow, and the
    restatement must keep at least two significant digits.
    """

    if len(target.replace(".", "").lstrip("0")) < 2:
        return False
    # Rounded to the decimals written: within half a unit of the last digit (4,625 million is
    # both $4.6 and $4.63 billion). Compared this way, not with round(), so a value exactly
    # halfway (4.625 -> 4.63) is not lost to binary floating point.
    half_unit = 0.5 * 10 ** -len(target.partition(".")[2]) * (1 + 1e-9)
    pairs = [
        (match.group(1).replace(",", ""), _SCALE_WORDS[match.group(2).casefold()])
        for match in _SCALED_NUMBER.finditer(answer)
    ]
    target_scales = {
        scale for value, scale in pairs if (value.rstrip("0").rstrip(".") if "." in value else value) == target
    }
    for value, scale in pairs:
        normalized = value.rstrip("0").rstrip(".") if "." in value else value
        if normalized not in cited_numbers:
            continue
        for target_scale in target_scales:
            if target_scale > scale and abs(float(value) * scale / target_scale - float(target)) <= half_unit:
                return True
    return False


_MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
)


def _date_assembled(date: str, given_numbers: set[str], evidence_text: str) -> bool:
    """A date put together from the question's year and a day the evidence names.

    "How many packets at the end of 2025?" + evidence "the cutoff of 17:00 on December 31"
    supports "December 31, 2025": the year is given, the day is retrieved.
    """

    year, month, day = date.split("-")
    if year not in given_numbers:
        return False
    month_name = _MONTH_NAMES[int(month) - 1]
    return bool(
        re.search(rf"\b{month_name}\s+0?{int(day)}\b", evidence_text)
        or re.search(rf"\b0?{int(day)}\s+{month_name[:3]}", evidence_text)
    )


def canonical_dates(value: str) -> str:
    """Rewrite 'February 14, 2025' and '14 February 2025' as '2025-02-14'."""

    def iso(year: str, month: str, day: str) -> str:
        month_number = _MONTHS[month.casefold()]
        return f"{year}-{month_number:02d}-{int(day):02d}" if 1 <= int(day) <= 31 else f"{month} {day} {year}"

    value = _MONTH_DAY_YEAR.sub(lambda m: iso(m.group(3), m.group(1), m.group(2)), value)
    return _DAY_MONTH_YEAR.sub(lambda m: iso(m.group(3), m.group(2), m.group(1)), value)


_SOURCE_REFERENCE = re.compile(
    r"\(?\b(?:lines?|pp?\.|pages?|rows?)\s+\d+(?:\s*[-–]\s*\d+)?\)?"  # (lines 158-174), rows 9-19
    r"|\b[\w.-]+\.(?:txt|md|csv|json|rst|ya?ml|pdf|docx|xlsx|html?)\b"  # annual_operations_2025.txt
    r"|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",  # evidence ids
    re.IGNORECASE,
)


def _strip_rendered_citations(value: str) -> str:
    """Remove citation labels and source references the model wrote into its prose.

    "According to annual_operations_2025.txt (lines 158-174), ..." names where a fact is,
    not a fact: file names, line numbers and evidence ids are not claims to check.
    """

    return _SOURCE_REFERENCE.sub(" ", re.sub(r"\[[^\]]+\]", " ", value))
