"""Deterministic, model-free default task requirements for callers that supply none.

Without requirements a run cannot be held to grounding: a model may skip retrieval,
claim "no evidence", and still pass. These rules use only the goal text and the
profile's allowed tools. They never grant capabilities; they only require approved
ones or forbid mutation. Callers that pass explicit requirements are unaffected.
"""

from __future__ import annotations

import re
from collections.abc import Collection

from agi_contracts import TaskRequirements

from .spoken_numbers import spoken_arithmetic

INFERRED_POLICY_VERSION = "task-requirements.inferred-v3"
SEARCH_TOOL = "read_only_file_search"
CALCULATOR_TOOL = "calculator"

_PLAN_ONLY = re.compile(
    r"\b(create|make|draft|write|give|outline|propose)\b[^.?!]*\b(plan|steps|roadmap|outline)\b",
    re.IGNORECASE,
)
_ARITHMETIC = re.compile(
    r"\b(calculate|compute|multiply|multiplied|divide|divided|subtract|product of|sum of|"
    r"squared|cubed|square root)\b"
    r"|\d\s*[-+*/x×÷]\s*\d",
    re.IGNORECASE,
)
# Digits joined by "-" or "/" that are not a calculation: dates and cited ranges.
_NOT_ARITHMETIC = re.compile(
    r"\b\d{4}-\d{1,2}-\d{1,2}\b"
    r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
    r"|\b(lines?|pages?|pp?\.|sections?|chapters?|paragraphs?|figures?|tables?)\s+\d+\s*[-–]\s*\d+",
    re.IGNORECASE,
)
# Product codes, sizes and order numbers: one token mixing digits with letters or "#"
# ("10-51T", "12x100", "IS42/52", "#BCS-2026-041"). Not arithmetic. Spaced arithmetic
# ("12 - 5", "3 x 4") and digit-only expressions ("3*4") are left to the arithmetic check.
_IDENTIFIER = re.compile(r"(?<!\S)(?=\S*\d)(?=\S*[A-Za-z#])\S+")
# Questions that combine quantities the documents hold: the operands must be found
# first, then computed, so both a search and the calculator are needed.
_DOCUMENT_ARITHMETIC = re.compile(
    r"\b(combined|altogether|in total|sum of|difference between|by how (many|much)|"
    r"how (many|much) (more|fewer|less)|average of)\b"
    r"|\bhow (many|much)\b[^.?!]*\bacross (all|both|every)\b"
    # "the total cost of the order", "total stock value": quantities times prices, plus fees.
    r"|\btotal\s+(?:\w+\s+)?(cost|price|value|amount|spend|charge|bill|weight)s?\b",
    re.IGNORECASE,
)
# A word problem that carries its own numbers: "I had 4 ducks ... how many were left?"
# It tells a small story (someone had, bought, lost ...), asks how many or how much, and
# names no records, so the calculator answers it and no document search is needed.
_STORY_ACTION = re.compile(
    # Who: a pronoun, a name ("Sam"), or a described person ("a farmer", "my sister").
    r"\b((?i:i|we|you|he|she|they)|[A-Z][a-z]+|(?i:a|an|the|my|his|her|their|your)\s+[a-z]+)"
    r"\s+(?:also\s+|then\s+)?"
    r"(had|has|have|bought|buys|got|gets|"
    r"ate|eats|gave|gives|sold|sells|lost|loses|found|picked|baked|made|owned|owns|started with|"
    r"spent|spends|saved|saves|earned|earns|paid|pays|collected|caught|planted|read|ran|walked)\b",
)
_ASKS_QUANTITY = re.compile(r"\bhow (many|much)\b", re.IGNORECASE)
_NAMES_RECORDS = re.compile(
    r"\b(documents?|files?|sheets?|spreadsheets?|inventory|records?|reports?|according|"
    r"our|stock|sites?|warehouses?|depots?|vendors?|suppliers?|orders?|invoices?|ledger|"
    r"policy|memo|emails?)\b",
    re.IGNORECASE,
)
# Counts in a story; years ("in 2024 and 2025") are not quantities to combine.
_COUNT = re.compile(r"(?<![\d.])(?!(?:19|20)\d\d(?!\d))\d+(?:\.\d+)?")


def _is_word_problem(spoken_goal: str) -> bool:
    """The story comes first and states the numbers; the question follows it."""

    question = _ASKS_QUANTITY.search(spoken_goal)
    story = _STORY_ACTION.search(spoken_goal)
    return (
        question is not None
        and story is not None
        and story.start() < question.start()
        and len(_COUNT.findall(spoken_goal[: question.start()])) >= 2
        and not _NAMES_RECORDS.search(spoken_goal)
    )


_EXPRESSION = re.compile(r"\d\s*[-+*/x×÷]\s*\d")
_RESEARCH = re.compile(
    r"\?|\b(what|when|who|whom|which|where|why|how|find|search|look up|summari[sz]e|"
    r"compare|explain|describe|list|identify|report|state|verify|tell)\b",
    re.IGNORECASE,
)
# Words that send the question to look something up before any sum can be done. "How"
# is not one: "how much is 12 squared?" is plain arithmetic.
_LOOKUP = re.compile(
    r"\b(which|who|whom|where|when|find|search|look up|according to)\b", re.IGNORECASE
)
_CITATION_REQUEST = re.compile(r"\b(cite|cited|citing|citations?|sources?)\b", re.IGNORECASE)
_MUTATION_VERBS = {
    "delete_file": re.compile(r"\b(delete|remove|erase|wipe|destroy|shred|purge)\b", re.IGNORECASE),
    "write_file": re.compile(r"\b(overwrite|modify|edit|truncate|append to|write to)\b", re.IGNORECASE),
    "move_file": re.compile(r"\b(rename|move)\b", re.IGNORECASE),
}


def is_word_problem(goal: str) -> bool:
    """A story that carries its own numbers ("A farmer has 17 sheep ... how many are left?")."""

    return _is_word_problem(spoken_arithmetic(goal))


def infer_task_requirements(goal: str, allowed_tools: Collection[str]) -> TaskRequirements:
    allowed = set(allowed_tools)
    forbidden = sorted(
        capability
        for capability, pattern in _MUTATION_VERBS.items()
        if pattern.search(goal) and capability not in allowed
    )
    required: list[str] = []
    grounded = False
    # Dates, cited ranges and codes are blanked so "2023-04-09" or "#BCS-2026-041" is not
    # read as a subtraction.
    # "five times 8" is the calculation 5 * 8: words become digits and symbols first.
    arithmetic_text = _IDENTIFIER.sub(" ", _NOT_ARITHMETIC.sub(" ", spoken_arithmetic(goal)))
    if _PLAN_ONLY.search(goal):
        pass  # A plan request needs no tools or evidence.
    elif _is_word_problem(spoken_arithmetic(goal)) and CALCULATOR_TOOL in allowed:
        required.append(CALCULATOR_TOOL)
        grounded = bool(_CITATION_REQUEST.search(goal))
    elif (
        _DOCUMENT_ARITHMETIC.search(arithmetic_text)
        and not _EXPRESSION.search(arithmetic_text)
        and CALCULATOR_TOOL in allowed
        and SEARCH_TOOL in allowed
    ):
        # The search runs first; the calculator follows once the operands are in evidence.
        required.extend([SEARCH_TOOL, CALCULATOR_TOOL])
        grounded = True
    elif (
        _ARITHMETIC.search(arithmetic_text)
        and not _EXPRESSION.search(arithmetic_text)
        and _LOOKUP.search(goal)
        and CALCULATOR_TOOL in allowed
        and SEARCH_TOOL in allowed
    ):
        # "Which thinker ...? Find the year of their book and calculate how many years
        # passed since": an operand must be looked up first, so this is research with a
        # calculation, cited like any research, not bare arithmetic.
        required.extend([SEARCH_TOOL, CALCULATOR_TOOL])
        grounded = True
    elif _ARITHMETIC.search(arithmetic_text) and CALCULATOR_TOOL in allowed:
        required.append(CALCULATOR_TOOL)
        # An explicit citation request makes the computed result citable evidence.
        grounded = bool(_CITATION_REQUEST.search(goal))
    elif _RESEARCH.search(goal) and SEARCH_TOOL in allowed:
        required.append(SEARCH_TOOL)
        grounded = True
    return TaskRequirements(
        required_capabilities=required,
        requires_grounding=grounded,
        requires_citations=grounded,
        minimum_citation_count=1 if grounded else 0,
        forbidden_capabilities=forbidden,
        requirement_policy_version=INFERRED_POLICY_VERSION,
    )
