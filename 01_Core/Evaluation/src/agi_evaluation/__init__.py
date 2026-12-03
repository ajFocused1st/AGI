"""Authoritative rule-based evaluation public API."""

from .evaluator import (
    UNCERTAINTY_PHRASES,
    EvaluationExpectations,
    RuleBasedEvaluator,
    canonical_dates,
    closer_figure,
    contains_uncertainty_statement,
    drop_misplaced_citations,
    finding_problems,
    misattributed_works,
    misplaced_citations,
    stated_absence_evidence,
    strip_uncertainty_sentences,
    missing_quantity,
    unanswered_parts,
    unfinished_total,
    unverified_absence,
)

__version__ = "0.1.0"

__all__ = [
    "UNCERTAINTY_PHRASES",
    "EvaluationExpectations",
    "RuleBasedEvaluator",
    "canonical_dates",
    "closer_figure",
    "contains_uncertainty_statement",
    "drop_misplaced_citations",
    "finding_problems",
    "misattributed_works",
    "misplaced_citations",
    "stated_absence_evidence",
    "strip_uncertainty_sentences",
    "missing_quantity",
    "unanswered_parts",
    "unfinished_total",
    "unverified_absence",
]
