"""Numbers and arithmetic written in words: "five times 8" means 5 * 8.

Used to route a spoken calculation to the calculator (not a document search) and to let
the calculator use the numbers the question states in words.
"""

from __future__ import annotations

import re

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000}
_WORD = "|".join(sorted([*_UNITS, *_TENS, *_SCALES], key=len, reverse=True))
# A run of number words: "five", "twenty-two", "three hundred and five", "a thousand".
_NUMBER_PHRASE = re.compile(
    rf"\b(?:a\s+(?=(?:hundred|thousand|million)\b))?(?:{_WORD})(?:(?:\s+and\s+|[\s-]+)(?:{_WORD}))*\b",
    re.IGNORECASE,
)
_OPERATORS = (
    (r"multiplied\s+by|times", "*"),
    (r"divided\s+by|over", "/"),
    (r"plus|added\s+to", "+"),
    (r"minus|less", "-"),
)
_NUMBER = r"\d+(?:\.\d+)?"


def _numbers_in_phrase(phrase: str) -> str:
    """A run of number words as one or more numbers, split where English would.

    "three hundred and five" is 305, but "five and twenty-two" is "5 and 22", and
    "five eight" is "5 8": a word that cannot continue the number starts a new one.
    """

    parts = re.split(r"(\s+and\s+|[\s-]+)", phrase)
    out: list[str] = []
    total = current = 0
    last: str | None = None  # "unit", "teen", "tens", "hundred", "scale"
    pending: list[str] = []  # separators since the last number word

    def flush() -> None:
        nonlocal total, current, last
        if last is not None:
            out.append(str(total + current))
        total = current = 0
        last = None

    for index, part in enumerate(parts):
        if index % 2:  # a separator
            pending.append(part)
            continue
        word = part.casefold()
        if word == "a":
            out.append(part)
            continue
        joined_by_and = any("and" in sep.casefold() for sep in pending)
        if word in _UNITS:
            kind = "teen" if _UNITS[word] >= 10 else "unit"
            fits = last in {None, "hundred", "scale"} or (last == "tens" and kind == "unit" and not joined_by_and)
            fits = fits and (not joined_by_and or last in {"hundred", "scale"})
        elif word in _TENS:
            kind = "tens"
            fits = last in {None, "hundred", "scale"} and (not joined_by_and or last in {"hundred", "scale"})
        elif word in _SCALES:
            kind = "hundred" if word == "hundred" else "scale"
            after_a = last is None and bool(out) and out[-1].casefold() == "a"
            fits = not joined_by_and and (last in {"unit", "teen", "tens"} or after_a)
            if kind == "hundred" and last in {"hundred", "scale"}:
                fits = False
        else:
            fits, kind = False, "other"
        if not fits and last is not None:
            flush()
            out.extend(pending)
        elif out and last is None:
            out.extend(pending)
        pending = []
        if kind == "other":
            out.append(part)
            continue
        if word in _SCALES:
            if last is None:  # "a thousand": the "a" is part of the number
                trail: list[str] = []
                while out and not out[-1].strip():
                    trail.append(out.pop())
                if out and out[-1].casefold() == "a":
                    out.pop()
                    current = 1
                else:
                    out.extend(reversed(trail))
            scale = _SCALES[word]
            if scale == 100:
                current = max(current, 1) * 100
            else:
                total += max(current, 1) * scale
                current = 0
        else:
            current += _UNITS.get(word, 0) + _TENS.get(word, 0)
        last = kind
    flush()
    out.extend(pending)
    return "".join(out)


def digits_for_number_words(text: str) -> str:
    """The text with number words written as digits ("five times 8" -> "5 times 8")."""

    return _NUMBER_PHRASE.sub(lambda match: _numbers_in_phrase(match.group(0)), text)


def spoken_arithmetic(text: str) -> str:
    """Number words as digits and operator words between numbers as symbols.

    "what is five times 8" -> "what is 5 * 8". Operator words are only replaced between
    two numbers, so "three times a week" or "minus the returns" stay as they are.
    """

    text = digits_for_number_words(text)
    for words, symbol in _OPERATORS:
        text = re.sub(rf"({_NUMBER})\s+(?:{words})\s+({_NUMBER})", rf"\1 {symbol} \2", text, flags=re.IGNORECASE)
    return text
