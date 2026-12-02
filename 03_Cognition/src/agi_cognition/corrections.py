"""Corrections: which figures a text replaces, and with what.

Records are rarely edited in place. A later notice says "the figure of 94 ... is withdrawn
and replaced by 89", an email says "the corrected surcharge comes down to $195", a change
log has Old Value and New Value columns. A reader who stops at the first figure reports a
number the record itself has retired. This module finds those statements in any text, so
the engine can look for corrections, prefer the current figure, and refuse an answer that
reports a superseded one as current.

Recognised, in any wording of these shapes:

- "<old> ... withdrawn and replaced by <new>", "<old> ... replaced by <new>"
- "changed / corrected / revised / lowered / raised ... from <old> to <new>"
- "the earlier / preliminary / provisional / original figure of <old> ... superseded /
  withdrawn / must not be ..."  (an old value on its own)
- "corrected / revised / replacement / accepted final ... <new>" and "... down to / up to <new>"
  in a sentence that speaks of a correction (a new value on its own)
- table rows whose columns are named Old ... / New ... (or Previous / Current, Before / After)
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

_NUMBER = r"\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$?\d+(?:\.\d+)?"
_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?](?!\d)|$)")

_REPLACED_BY = re.compile(
    rf"(?P<old>{_NUMBER})(?:(?!\b(?:replaced|superseded)\b)[^.!?\n]){{0,200}}?"
    rf"\b(?:withdrawn and replaced|replaced|superseded)\s+by\s+(?P<new>{_NUMBER})",
    re.IGNORECASE,
)
_FROM_TO = re.compile(
    rf"\b(?:changed|corrected|revised|amended|updated|lowered|raised|reduced|increased|"
    rf"adjusted|cut|moved)\b[^.!?\n]{{0,80}}?\bfrom\s+(?P<old>{_NUMBER})\s+to\s+(?P<new>{_NUMBER})",
    re.IGNORECASE,
)
_OLD_ALONE = re.compile(
    rf"\b(?:earlier|preliminary|provisional|original|previous|prior|initial|superseded|"
    rf"withdrawn|old)\b(?:\s+[\w-]+){{0,5}}?\s+(?:of\s+)?(?P<old>{_NUMBER})\b"
    rf"(?=[^.!?\n]{{0,160}}\b(?:superseded|withdrawn|must not|no longer|replaced|retired|"
    rf"obsolete|not be (?:used|reported)|historical)\b)",
    re.IGNORECASE,
)
_NEW_ALONE = re.compile(
    rf"\b(?:corrected|revised|replacement|amended|updated|accepted final|final accepted|"
    rf"accepted)\b(?:\s+[\w-]+){{0,5}}?\s+(?:of\s+|is\s+|to\s+|down to\s+|up to\s+|at\s+|:\s*)?"
    rf"(?P<new>{_NUMBER})\b"
    rf"|\b(?:down|up)\s+to\s+(?P<new2>{_NUMBER})\b",
    re.IGNORECASE,
)
_SPEAKS_OF_CORRECTION = re.compile(
    r"\b(correct\w*|revis\w*|replac\w*|supersed\w*|withdraw\w*|amend\w*|mistake\w*|error\w*|"
    r"wrong\w*|accepted final|final accepted|updated?)\b",
    re.IGNORECASE,
)
_ROW = re.compile(r"^Row \d+ \| (.*)$")
_OLD_COLUMN = re.compile(r"^(old|previous|prior|before|original|was)\b", re.IGNORECASE)
_NEW_COLUMN = re.compile(r"^(new|current|after|revised|corrected|now|is)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Correction:
    """One correction: the value it retires and/or the value it puts in place."""

    old: Decimal | None
    new: Decimal | None
    statement: str  # the sentence or row it was read from

    def describe(self) -> str:
        if self.old is not None and self.new is not None:
            return f"{_plain(self.old)} was replaced by {_plain(self.new)}"
        if self.old is not None:
            return f"{_plain(self.old)} is superseded"
        return f"{_plain(self.new)} is the corrected value"  # type: ignore[arg-type]


def number(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace("$", "").replace(",", "")).normalize()
    except (InvalidOperation, ValueError):
        return None


def _plain(value: Decimal) -> str:
    return format(value.normalize(), "f")


def find_corrections(text: str) -> list[Correction]:
    """Every correction stated in the text, in order; empty when it states none."""

    found: list[Correction] = []
    seen: set[tuple[Decimal | None, Decimal | None]] = set()

    def add(old: str | None, new: str | None, statement: str, *, alone: bool = False) -> None:
        if alone and _is_date_part(old or new or "", statement):
            return  # "the final accepted 2025 figures", "dispatch on April 4"
        pair = (number(old) if old else None, number(new) if new else None)
        if pair == (None, None) or pair[0] == pair[1] or pair in seen:
            return
        seen.add(pair)
        found.append(Correction(old=pair[0], new=pair[1], statement=" ".join(statement.split())[:300]))

    for line in text.splitlines():
        row = _ROW.match(line.strip())
        if row:
            cells = dict(
                (name.strip(), value.strip())
                for name, _, value in (part.partition(":") for part in row.group(1).split(" | "))
                if value.strip()
            )
            old = next((v for k, v in cells.items() if _OLD_COLUMN.match(k)), None)
            new = next((v for k, v in cells.items() if _NEW_COLUMN.match(k)), None)
            if old and new and number(old) is not None and number(new) is not None:
                add(old, new, line)
            continue
        for sentence in _SENTENCE.findall(line):
            paired: set[str] = set()
            for pattern in (_REPLACED_BY, _FROM_TO):
                for match in pattern.finditer(sentence):
                    add(match.group("old"), match.group("new"), sentence)
                    paired |= {match.group("old"), match.group("new")}
            for match in _OLD_ALONE.finditer(sentence):
                if match.group("old") not in paired:
                    add(match.group("old"), None, sentence, alone=True)
            if _SPEAKS_OF_CORRECTION.search(sentence):
                for match in _NEW_ALONE.finditer(sentence):
                    value = match.group("new") or match.group("new2")
                    if value not in paired:
                        add(None, value, sentence, alone=True)
    return found


_MONTH = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)


def _is_date_part(value: str, statement: str) -> bool:
    """A year (1900-2099) or a day written next to a month name."""

    if re.fullmatch(r"(?:19|20)\d\d", value):
        return True
    escaped = re.escape(value)
    return bool(
        re.search(rf"\b(?:{_MONTH})\.?\s+{escaped}\b|\b{escaped}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTH})\b",
                  statement, re.IGNORECASE)
    )


def superseded_values(texts: Iterable[str]) -> set[Decimal]:
    """Values the texts retire, minus any that some correction also puts in place."""

    corrections = [item for text in texts for item in find_corrections(text)]
    retired = {item.old for item in corrections if item.old is not None}
    current = {item.new for item in corrections if item.new is not None}
    return retired - current
