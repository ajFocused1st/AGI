"""Composition: answer a multi-fact calculation by filling named blanks, not by juggling.

"What is the total cost of the order?" needs quantities from one document, prices from a
spreadsheet and a fee from a later email. A small model asked to do it all at once loses
track. Here the work is split so that no step holds more than one fact:

1. the model writes a formula with named blanks ("qty_a * price_a + fee") and a search for
   each blank (``CompositionPlan``);
2. the software searches for each blank;
3. the model picks each blank's value and the passage that states it;
4. the software keeps a value only if that passage really contains it (``verify_slot``);
5. the software computes the formula exactly (``expression_for``) - through the calculator,
   so the result is citable evidence like any other.

This module is the pure part: reading and checking plans and values. Nothing here calls a
model or a tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from .corrections import number

MAX_SLOTS = 6
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_FORMULA_TOKEN = re.compile(r"\s*(?:(?P<name>[A-Za-z_][A-Za-z0-9_]*)|(?P<number>\d+(?:\.\d+)?)|(?P<op>[-+*/()]))")
_VALUE_IN_TEXT = re.compile(r"\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class Slot:
    name: str  # "price_tube"
    describe: str  # "unit price of the Butyl inner tube WHL-304 in the inventory sheet"
    search: str  # a search query that should find the passage stating it


@dataclass(frozen=True)
class CompositionPlan:
    formula: str  # "qty_tire * price_tire + qty_tube * price_tube + freight"
    slots: tuple[Slot, ...]


class PlanError(ValueError):
    """The model's plan cannot be used; the reason says why."""


def read_plan(raw: object) -> CompositionPlan:
    """A checked plan from the model's JSON, or PlanError.

    The formula may use only its slot names, numbers, + - * / and parentheses, and must
    use every slot it declares; at most six slots.
    """

    if not isinstance(raw, dict):
        raise PlanError("the plan is not an object")
    formula = raw.get("formula")
    slots_raw = raw.get("slots")
    if not isinstance(formula, str) or not formula.strip():
        raise PlanError("the plan has no formula")
    if not isinstance(slots_raw, list) or not slots_raw:
        raise PlanError("the plan has no slots")
    slots: list[Slot] = []
    for item in slots_raw[: MAX_SLOTS + 1]:
        if not isinstance(item, dict):
            raise PlanError("a slot is not an object")
        name = str(item.get("name", "")).strip().casefold()
        describe = " ".join(str(item.get("describe", "")).split())[:200]
        search = " ".join(str(item.get("search", "") or describe).split())[:200]
        if not _NAME.match(name):
            raise PlanError(f"slot name {name!r} must be lower_case_with_underscores")
        if not describe:
            raise PlanError(f"slot {name} does not say what it holds")
        slots.append(Slot(name=name, describe=describe, search=search))
    if len(slots) > MAX_SLOTS:
        raise PlanError(f"at most {MAX_SLOTS} slots")
    names = [slot.name for slot in slots]
    if len(set(names)) != len(names):
        raise PlanError("slot names repeat")
    used = set(_formula_names(formula))
    if not used:
        raise PlanError("the formula uses no slot")
    unknown = used - set(names)
    if unknown:
        raise PlanError(f"the formula uses undeclared names: {', '.join(sorted(unknown))}")
    unused = set(names) - used
    if unused:
        raise PlanError(f"declared slots the formula never uses: {', '.join(sorted(unused))}")
    return CompositionPlan(formula=" ".join(formula.split()), slots=tuple(slots))


def _formula_names(formula: str) -> list[str]:
    names: list[str] = []
    position = 0
    text = formula.strip()
    while position < len(text):
        match = _FORMULA_TOKEN.match(text, position)
        if not match or match.end() == position:
            raise PlanError(f"the formula may hold only slot names, numbers and + - * / ( ): {formula!r}")
        if match.group("name"):
            names.append(match.group("name").casefold())
        position = match.end()
    return names


def verify_slot(value: object, excerpt: str) -> Decimal | None:
    """The value as a number if the cited passage states it; None otherwise.

    "$56.00" in the passage supports 56, "1,184" supports 1184, "6.5" supports 6.5. A value
    the passage does not contain is the model's guess and is refused.
    """

    wanted = number(str(value)) if value is not None else None
    if wanted is None:
        return None
    stated = {number(match) for match in _VALUE_IN_TEXT.findall(excerpt)}
    return wanted if wanted in stated else None


def expression_for(plan: CompositionPlan, values: dict[str, Decimal]) -> str:
    """The formula with every slot replaced by its verified value, for the calculator."""

    missing = [slot.name for slot in plan.slots if slot.name not in values]
    if missing:
        raise PlanError(f"no verified value for: {', '.join(missing)}")

    def replace(match: re.Match[str]) -> str:
        if match.group("name"):
            return format(values[match.group("name").casefold()], "f")
        return match.group(0).strip()

    return " ".join(
        replace(match) for match in _FORMULA_TOKEN.finditer(plan.formula) if match.group(0).strip()
    )
