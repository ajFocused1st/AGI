"""Command-line entry point for a live, explicitly configured Ollama run."""

from __future__ import annotations

import argparse
import sys
import asyncio
from collections.abc import Sequence

from agi_memory import Conversation, taught_fact_text

from .dependencies import build_engine
from .settings import load_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Research approved local documents safely.")
    parser.add_argument(
        "--goal",
        help="Research question or calculation goal; omit to ask questions interactively",
    )
    parser.add_argument("--config", help="Path to a project YAML configuration")
    parser.add_argument(
        "--tier",
        choices=("fast", "standard", "deep", "max"),
        help="Reasoning budget tier for this run",
    )
    parser.add_argument("--json", action="store_true", help="Print the full response as JSON")
    return parser


async def _run(arguments: argparse.Namespace) -> int:
    settings = load_settings(arguments.config)
    if arguments.tier:
        settings = settings.model_copy(update={"reasoning_tier": arguments.tier})
    engine = build_engine(settings)
    notice = engine.unreadable_files_notice()
    if notice:
        print(notice, file=sys.stderr)
    if arguments.goal:
        try:
            return await _ask(engine, arguments.goal, arguments.json)
        except Exception as error:
            print(f"error: {type(error).__name__}: {error}")
            return 1
    print("Ask a question (press Enter on an empty line, or type exit, to quit).")
    print("Follow-ups work: ask 'and the South site?' after a question. Type new to start over.")
    print("Teach it: 'remember that ...'. Type facts to list them, 'forget fact 3' to remove one.")
    conversation = Conversation()
    while True:
        try:
            goal = _read_question().replace("﻿", "").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not goal or goal.casefold() in {"exit", "quit"}:
            return 0
        if goal.casefold() in {"new", "reset"}:
            conversation.clear()
            print("Started a new conversation.")
            continue
        if _fact_command(engine, goal):
            continue
        print("Researching...")
        try:
            await _ask(engine, goal, arguments.json, conversation=conversation)
        except Exception as error:  # keep the session alive after one failed question
            print(f"error: {type(error).__name__}: {error}")


def _fact_command(engine: object, message: str) -> bool:
    """Handle "remember that ...", "facts" and "forget fact N"; True if it was one."""

    folded = message.casefold().strip()
    try:
        if folded == "facts":
            facts = engine.facts()  # type: ignore[attr-defined]
            print("\n".join(f"  {fact.fact_id}. {fact.text}" for fact in facts) or "No taught facts yet.")
            return True
        if folded.startswith("forget fact "):
            number = folded.removeprefix("forget fact ").strip().lstrip("#")
            if not number.isdigit():
                print("Say 'forget fact' and the fact's number, e.g. forget fact 3.")
            elif engine.forget_fact(int(number)):  # type: ignore[attr-defined]
                print(f"Forgot fact {number}.")
            else:
                print(f"There is no fact {number}.")
            return True
        fact = taught_fact_text(message)
        if fact is not None:
            stored = engine.teach(fact)  # type: ignore[attr-defined]
            print(f"I'll remember (fact {stored.fact_id}): {stored.text}")
            return True
    except ValueError as error:
        print(error)
        return True
    return False


def _read_question() -> str:
    """One question, even when a pasted question spans several lines.

    A paste arrives all at once, so on Windows any lines still waiting in the console
    buffer right after Enter belong to the same question and are joined to it.
    """

    text = input("\n> ")
    try:
        import msvcrt
    except ImportError:
        return text
    import time

    time.sleep(0.05)
    while msvcrt.kbhit():
        text += " " + input()
        time.sleep(0.05)
    return text


async def _ask(
    engine: object, goal: str, as_json: bool, *, conversation: Conversation | None = None
) -> int:
    resolved = await engine.resolve(goal, conversation)  # type: ignore[attr-defined]
    if resolved != " ".join(goal.split()):
        print(f"(understood as: {resolved})")
    response = await engine.research(resolved, asked_as=goal)  # type: ignore[attr-defined]
    if conversation is not None:
        conversation.add(resolved, response.answer)
    if as_json:
        print(response.model_dump_json(indent=2))
    else:
        print(response.answer)
        print(f"\nrun_id: {response.run_id}")
        if response.evaluation is not None:
            print(f"evaluation: {response.evaluation.verdict.value}")
        confidence = _confidence_of(engine, str(response.run_id))
        if confidence:
            print(f"confidence: {confidence['level']} ({'; '.join(confidence['reasons'])})")
    return 0 if response.status.value == "completed" else 1


def _confidence_of(engine: object, run_id: str) -> dict | None:
    """The confidence the runtime recorded for a run, read from its run log."""

    import json  # noqa: PLC0415

    root = getattr(engine, "runtime_root", None)
    if root is None:
        return None
    try:
        record = json.loads((root / "logs" / run_id / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return (record.get("metadata") or {}).get("confidence")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return asyncio.run(_run(arguments))
    except KeyboardInterrupt:
        # Ctrl+C is the normal way to stop mid-question; no traceback for it.
        print("\nStopped.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
