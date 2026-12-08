"""Score the engine against a dataset's answer key (10_Benchmarks/Datasets/<name>/answer_key.jsonl).

The answer key is the referee: it says whether each answer is right. The engine's own verdict is
then compared with it. A wrong answer the engine marked "passed" is a false pass, the dangerous
kind of disagreement because a user would trust it. A right answer it did not pass is a safe miss.

Usage (from 11_Projects/OperatorResearchEngine):
  python -m operator_research_engine.answer_key check <dataset>
  python -m operator_research_engine.answer_key run <dataset> [--config configs/real.yaml] [--runs 3]
  python -m operator_research_engine.answer_key run <dataset> --only 27,30   (just those questions)
  python -m operator_research_engine.answer_key probe <dataset>   (retrieval only, no model: seconds)
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agi_agent_runtime.runtime import DOCUMENT_QUERY_CHARS, FALLBACK_NOTE
from agi_evaluation import contains_uncertainty_statement

from operator_research_engine.settings import ProjectSettings, default_runtime_root, load_settings

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
DATASETS_ROOT = WORKSPACE_ROOT / "10_Benchmarks" / "Datasets"
PROFILES_ROOT = WORKSPACE_ROOT / "02_Agents" / "Profiles"
# Unseen test sets live outside the repo, so neither the public history nor anyone tuning the
# engine sees their answers. Each holds answer_key.jsonl, documents/ and its own profile.yaml.
EXTERNAL_DATASETS_ROOT = default_runtime_root(WORKSPACE_ROOT) / "external_datasets"

_NOT_STATED = re.compile(
    r"\b(not (published|disclosed|available|stated|mentioned|recorded|specified|provided)|withheld|"
    r"(none|no part) of the (text|evidence|documents?|excerpts?|passages?) "
    r"(mentions|states|identifies|names|specifies|contains?|includes?|provides?|gives?))\b"
)


def normalize(text: str) -> str:
    text = text.casefold().replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 14,235 -> 14235
    return " ".join(text.split())


_UNIT_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS_WORDS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
# "one" is left alone: "one of the sites" is rarely the number 1.
_NUMBER_WORDS = re.compile(
    rf"\b({'|'.join(_TENS_WORDS)})(?:[\s-]+({'|'.join(_UNIT_WORDS[1:10])}))?\b"
    rf"|\b({'|'.join(_UNIT_WORDS[2:] + ['zero'])})\b"
)


def digits_for_number_words(text: str) -> str:
    """Normalized text with number words as digits: "twenty-two units" -> "22 units"."""

    def replace(match: re.Match[str]) -> str:
        tens, unit, single = match.groups()
        if tens:
            return str(_TENS_WORDS[tens] + (_UNIT_WORDS.index(unit) if unit else 0))
        return str(_UNIT_WORDS.index(single))

    return _NUMBER_WORDS.sub(replace, text)


def load_key(path: Path) -> list[dict[str, Any]]:
    items = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip():
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"answer key line {number} is not valid JSON: {exc}") from exc
    return items


def contains_value(text: str, value: str) -> bool:
    """Whether normalized ``text`` contains ``value`` as a whole: a number must not be part
    of a longer one ("15" is not in "150lm" or "15.5", but is in "$15" and "15.00")."""

    value = normalize(value)
    if not value:
        return False
    before = r"(?<![\d.])" if value[0].isdigit() else ""
    after = r"(?!\d|\.\d*[1-9])" if value[-1].isdigit() else ""
    return re.search(before + re.escape(value) + after, text) is not None


_ANSWER_NUMBER = re.compile(r"(?<![\w.])\(?-?\$?(\d[\d,]*(?:\.\d+)?|\.\d+)\)?")


def _numbers_in(text: str) -> list[float]:
    return [float(match.group(1).replace(",", "")) for match in _ANSWER_NUMBER.finditer(text)]


def _key_tolerance(item: dict[str, Any], value: float) -> float:
    """1% of the value, or half the key's last written digit when that is wider: a key of
    "0.7" accepts 0.66, which rounds to it."""
    written = str(item.get("answer", ""))
    decimals = re.search(r"\.(\d+)", written)
    half_digit = 0.5 * 10 ** -(len(decimals.group(1)) if decimals else 0)
    return max(abs(value) * float(item.get("number_tolerance", 0.01)), half_digit)


_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
# Text in an answer's lead that holds digits but no quantity: citations, evidence ids, dates.
_NOT_QUANTITIES = (
    re.compile(r"\[[^\]]*\]"),  # [FILE.pdf (page 66)]
    re.compile(r"\((?:[^()]*\b(?:evidence|page|pages)\b[^()]*)\)", re.IGNORECASE),
    re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE),
    re.compile(rf"\b(?:{_MONTHS})\s+\d{{1,2}}(?:,\s*(?:19|20)\d\d)?", re.IGNORECASE),
    re.compile(r"\bpages?\s+\d+(?:\s*[-–]\s*\d+)?", re.IGNORECASE),
    re.compile(r"(?<![\w.,$])(?:19|20)\d\d(?![\w,%]|\.\d)"),  # a year
)


def _stated_answer(answer: str) -> float | None:
    """The figure an answer gives: the last quantity in its first paragraph.

    A worked answer lists its inputs and ends on the result ("cash from operations was
    $3,189.6 million and capex $460.8 million, so free cash flow was $2,728.8 million"); a
    plain answer has one figure ("about $4.6 billion" after "$4,625 million" is the same
    figure restated). Dates, years, page numbers and citation ids are not quantities.
    """

    lead = answer.strip().split("\n\n", 1)[0]
    for pattern in _NOT_QUANTITIES:
        lead = pattern.sub(" ", lead)
    numbers = _numbers_in(lead)
    return numbers[-1] if numbers else None


def matches_number(item: dict[str, Any], answer: str) -> bool:
    """Numeric keys (``"number"``): right when the figure the answer states (see
    ``_stated_answer``) is the value, within tolerance, at any common scale ($1.58 billion for
    1577 million; 0.2426 for 24.26%). Sign is ignored, since "fell 1.2%" states -1.2%
    correctly. An input of the calculation that happens to be near the key does not count."""
    expected = abs(float(item["number"]))
    tolerance = _key_tolerance(item, expected)
    found = _stated_answer(answer)
    scales = (1, 1e3, 1e-3, 1e6, 1e-6, 100, 0.01)
    return found is not None and any(abs(found * scale - expected) <= tolerance for scale in scales)


def is_correct(item: dict[str, Any], answer: str) -> bool:
    """Whether an answer matches the key. Passages shown in place of an answer never count."""
    if answer.startswith(FALLBACK_NOTE):
        return False
    if item.get("number") is not None:
        return matches_number(item, answer)
    normalized = normalize(answer)
    accepted = [a for a in [item.get("answer", "")] + list(item.get("accept") or []) if a]
    if item.get("not_in_documents"):
        return (
            contains_uncertainty_statement(answer)
            or any(contains_value(normalized, a) for a in item.get("accept") or [] if a)
            or bool(_NOT_STATED.search(normalized))
        )
    # A number may be written in words ("twenty-two"); either spelling counts.
    spellings = {normalized, digits_for_number_words(normalized)}
    # A list answer ("all_of") is right when it names every item, in any order.
    if item.get("all_of"):
        return any(all(contains_value(text, part) for part in item["all_of"]) for text in spellings)
    return any(contains_value(text, a) for text in spellings for a in accepted)


def rejected_mentions(item: dict[str, Any], answer: str) -> list[str]:
    normalized = normalize(answer)
    return [r for r in item.get("reject") or [] if r and contains_value(normalized, r)]


@dataclass(frozen=True)
class Dataset:
    name: str
    root: Path
    key: list[dict[str, Any]]

    @property
    def documents(self) -> Path:
        return self.root / "documents"

    @property
    def profile(self) -> Path:
        own = self.root / "profile.yaml"
        if own.is_file():
            return own
        return PROFILES_ROOT / f"researcher_{self.name.removesuffix('_v1')}.yaml"


def load_dataset(name: str, external_root: Path | None = None) -> Dataset:
    """A dataset from 10_Benchmarks/Datasets, or else from the external (unversioned) root."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("dataset must be a bare dataset folder name")
    root = DATASETS_ROOT / name
    if not root.is_dir():
        root = (external_root or EXTERNAL_DATASETS_ROOT) / name
    return Dataset(name=name, root=root, key=load_key(root / "answer_key.jsonl"))


_SCRIPT_OR_STYLE = re.compile(r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>")
# Tags that start a new line of text; any other tag (<b>, <span>, <a>) joins text directly.
_BLOCK_TAG = re.compile(
    r"(?i)</?(p|div|br|li|ul|ol|tr|td|th|table|thead|tbody|h[1-6]|nav|main|footer|header|section)\b[^>]*>"
)
_TAG = re.compile(r"<[^>]+>")


def _visible_html_text(source: str) -> str:
    """What a reader sees: no markup, and nothing inside <script> or <style>."""
    text = _BLOCK_TAG.sub("\n", _SCRIPT_OR_STYLE.sub(" ", source))
    return html.unescape(_TAG.sub("", text))


def _cell_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class _Workbooks:
    """Spreadsheet cells by "Sheet!Cell", loaded on first use (openpyxl is only needed here)."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._loaded: dict[str, Any] = {}

    def cell(self, file: str, location: str) -> str | None:
        if file not in self._loaded:
            import openpyxl  # noqa: PLC0415 - only spreadsheet keys need it

            self._loaded[file] = openpyxl.load_workbook(self._folder / file, data_only=True)
        sheet, _, cell = location.partition("!")
        workbook = self._loaded[file]
        if sheet not in workbook.sheetnames or not cell:
            return None
        return _cell_text(workbook[sheet][cell].value)


def check(dataset: Dataset) -> int:
    """Check the key itself: quotes appear verbatim and calculations are right.

    Text quotes must appear in the file; HTML quotes in its visible text (never only in a
    script); spreadsheet quotes must equal the cell named by ``location`` ("Sheet!B7").
    """
    documents = {
        path.name: normalize(path.read_text(encoding="utf-8-sig"))
        for path in sorted(dataset.documents.glob("*.txt"))
    }
    documents |= {
        path.name: normalize(_visible_html_text(path.read_text(encoding="utf-8-sig")))
        for path in sorted(dataset.documents.glob("*.htm*"))
    }
    workbooks = _Workbooks(dataset.documents)
    problems = 0
    counts: dict[str, int] = {}
    for item in dataset.key:
        category = item.get("category", "?")
        counts[category] = counts.get(category, 0) + 1
        # External keys name their document (often a PDF, which has no quote check here).
        document = item.get("document")
        if document and not (dataset.documents / document).is_file():
            print(f"Q{item['id']}: document {document!r} is missing")
            problems += 1
        if item.get("number") is not None and not isinstance(item["number"], int | float):
            print(f"Q{item['id']}: number must be numeric, not {item['number']!r}")
            problems += 1
        for source in item.get("sources") or []:
            file = source.get("file", "")
            quote = normalize(str(source.get("quote", "")))
            if file.endswith(".xlsx") and (dataset.documents / file).is_file():
                location = source.get("location", "")
                cell = workbooks.cell(file, location)
                if cell is None:
                    print(f"Q{item['id']}: no cell {location!r} in {file}")
                    problems += 1
                elif normalize(cell) != quote:
                    print(f"Q{item['id']}: {file} {location} holds {cell!r}, not the quoted text")
                    problems += 1
                continue
            text = documents.get(file)
            if text is None:
                print(f"Q{item['id']}: unknown file {file!r}")
                problems += 1
            elif quote not in text:
                print(f"Q{item['id']}: quote not found verbatim in {file}")
                problems += 1
        calculation = item.get("calculation")
        if calculation:
            left, _, right = calculation.partition("=")
            if not re.fullmatch(r"[\d\s.,+\-*/()]+", left):
                print(f"Q{item['id']}: calculation has more than numbers and + - * /: {calculation!r}")
                problems += 1
                continue
            value = eval(left.replace(",", ""), {"__builtins__": {}})  # noqa: S307 - digits only
            if abs(float(value) - float(right.replace(",", "").strip())) > 1e-9:
                print(f"Q{item['id']}: calculation wrong: {calculation}")
                problems += 1
    print("categories:", counts, "| total:", sum(counts.values()))
    print("problems found:", problems)
    return problems


def score(item: dict[str, Any], answer: str, verdict: str, evidence_text: str | None) -> dict[str, Any]:
    # A crash's "answer" is the error text; digits in its run id must never score as a figure.
    correct = verdict != "crashed" and is_correct(item, answer)
    quotes = [s["quote"] for s in item.get("sources") or []]
    retrieved = None
    if evidence_text is not None and quotes:
        retrieved = all(normalize(q) in normalize(evidence_text) for q in quotes)
    return {
        "id": item["id"],
        "category": item.get("category"),
        "correct": correct,
        "app_verdict": verdict,
        "false_pass": verdict == "passed" and not correct,
        "safe_miss": verdict != "passed" and correct,
        "fallback": answer.startswith(FALLBACK_NOTE),
        "mentions_rejected": rejected_mentions(item, answer),
        "evidence_had_quotes": retrieved,
        "question": item["question"],
        "expected": item.get("answer"),
        "answer": answer,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    by_category: dict[str, dict[str, int]] = {}
    for row in rows:
        entry = by_category.setdefault(row["category"], {"total": 0, "right": 0, "agree": 0})
        entry["total"] += 1
        entry["right"] += row["correct"]
        entry["agree"] += not (row["false_pass"] or row["safe_miss"])
    return {
        "total": total,
        "right": sum(r["correct"] for r in rows),
        "agreement": sum(not (r["false_pass"] or r["safe_miss"]) for r in rows),
        "false_passes": [r["id"] for r in rows if r["false_pass"]],
        "safe_misses": [r["id"] for r in rows if r["safe_miss"]],
        "fallbacks": [r["id"] for r in rows if r["fallback"]],
        "crashes": [r["id"] for r in rows if r["app_verdict"] == "crashed"],
        "by_category": by_category,
        # Calibration: how often answers at each confidence level are actually right.
        "by_confidence": {
            level: {
                "total": sum(1 for r in rows if r.get("confidence") == level),
                "right": sum(1 for r in rows if r.get("confidence") == level and r["correct"]),
            }
            for level in ("high", "medium", "low")
            if any(r.get("confidence") == level for r in rows)
        },
    }


def across_runs(runs: list[list[dict[str, Any]]]) -> dict[str, Any]:
    ids = [row["id"] for row in runs[0]]
    right_counts = {i: sum(row["correct"] for run in runs for row in run if row["id"] == i) for i in ids}
    false_pass_counts = {
        i: sum(row["false_pass"] for run in runs for row in run if row["id"] == i) for i in ids
    }
    totals = [summarize(run) for run in runs]
    return {
        "runs": len(runs),
        "right_per_run": [t["right"] for t in totals],
        "agreement_per_run": [t["agreement"] for t in totals],
        "false_passes_per_run": [len(t["false_passes"]) for t in totals],
        "always_right": [i for i, n in right_counts.items() if n == len(runs)],
        "sometimes_right": [i for i, n in right_counts.items() if 0 < n < len(runs)],
        "never_right": [i for i, n in right_counts.items() if n == 0],
        "ever_false_pass": [i for i, n in false_pass_counts.items() if n],
    }


def answer_target_found(item: dict[str, Any], match: dict[str, Any]) -> bool:
    """Whether one search match holds where the key says the answer is: the named page of the
    named document (external keys), or a passage holding a source quote (written keys)."""
    if item.get("document"):
        if match.get("relative_path") != item["document"]:
            return False
        pages = {page for page in item.get("pages") or [] if page is not None}
        # Keys may count pages from 0 or from 1; either neighbouring page counts.
        wanted = pages | {page + 1 for page in pages}
        found = re.match(r"pages? (\d+)(?:-(\d+))?", match.get("location") or "")
        if not found:
            return False
        first = int(found.group(1))
        last = int(found.group(2) or first)
        return any(first <= page <= last for page in wanted)
    snippet = normalize(match.get("snippet") or "")
    return any(
        normalize(str(source.get("quote", ""))) in snippet
        for source in item.get("sources") or []
        if source.get("file") == match.get("relative_path") and source.get("quote")
    )


def probe_item(item: dict[str, Any], matches: list[dict[str, Any]]) -> dict[str, Any]:
    """Where the answer's passage ranked in one search (None when it was not returned)."""
    rank = next((n for n, match in enumerate(matches, 1) if answer_target_found(item, match)), None)
    document = item.get("document") or next(
        (s.get("file") for s in item.get("sources") or [] if s.get("file")), None
    )
    return {
        "id": item["id"],
        "answer_rank": rank,
        "document_returned": document is not None
        and any(match.get("relative_path") == document for match in matches),
    }


async def probe(dataset: Dataset, config: Path, max_matches: int = 20) -> dict[str, Any]:
    """Retrieval only, no model: search with each question exactly as the engine's own
    question search does (the whole question, up to DOCUMENT_QUERY_CHARS), and report whether
    the answer's passage comes back and at what rank. Seconds per question, so retrieval
    changes can be tried without a full run."""
    from agi_tools import ReadOnlyFileSearch, ReadOnlyFileSearchConfig, SearchRoot
    from agi_tools.file_search import ReadOnlyFileSearchInput

    from operator_research_engine.dependencies import SharedCaches

    settings = settings_for(dataset, config)
    shared = SharedCaches()
    search = ReadOnlyFileSearch(
        ReadOnlyFileSearchConfig(
            roots=tuple(
                SearchRoot(label=f"documents{n}", path=path) for n, path in enumerate(settings.document_roots, 1)
            )
        ),
        embedder=shared.embedder(settings),
        extractor=shared.extractor(settings),
    )
    search.warm_up()
    rows = []
    for item in dataset.key:
        if item.get("not_in_documents"):
            continue
        query = " ".join(item["question"].split())[:DOCUMENT_QUERY_CHARS].strip()  # as the runtime does
        output = await search.run(ReadOnlyFileSearchInput(query=query, max_matches=max_matches))
        row = probe_item(item, [match.model_dump() for match in output.matches])
        rows.append(row)
        rank = row["answer_rank"]
        print(
            f"Q{row['id']:>2} answer {'rank ' + str(rank) if rank else 'NOT returned':<13} "
            f"document {'returned' if row['document_returned'] else 'MISSING'}",
            flush=True,
        )
    total = len(rows)
    report = {
        "dataset": dataset.name,
        "questions": total,
        "max_matches": max_matches,
        "answer_returned": sum(r["answer_rank"] is not None for r in rows),
        "answer_in_top_5": sum(r["answer_rank"] is not None and r["answer_rank"] <= 5 for r in rows),
        "document_returned": sum(r["document_returned"] for r in rows),
        "missed": [r["id"] for r in rows if r["answer_rank"] is None],
    }
    print(
        f"\nanswer passage returned {report['answer_returned']}/{total} "
        f"(top 5: {report['answer_in_top_5']}); right document returned {report['document_returned']}/{total}"
    )
    stamp = datetime.now(UTC).strftime("%Y-%m-%d_%H%M%S")
    directory = settings.runtime_root / "retrieval_probes" / dataset.name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stamp}.json").write_text(json.dumps(report | {"rows": rows}, indent=2), encoding="utf-8")
    return report


def settings_for(dataset: Dataset, config: Path) -> ProjectSettings:
    settings = load_settings(config)
    return settings.model_copy(
        update={
            "profile_path": dataset.profile.resolve(),
            "document_roots": (dataset.documents.resolve(),),
        }
    )


async def run_once(dataset: Dataset, settings: ProjectSettings, output: Path) -> list[dict[str, Any]]:
    from operator_research_engine.dependencies import build_engine

    engine = build_engine(settings)
    rows = []
    with output.open("w", encoding="utf-8") as handle:
        for item in dataset.key:
            evidence_text = None
            run_id = ""
            confidence = None
            try:
                response = await engine.research(item["question"])
                answer, verdict, run_id = (
                    response.answer,
                    response.evaluation.verdict.value,
                    str(response.run_id),
                )
                log = settings.runtime_root / "logs" / run_id / "run.json"
                if log.exists():
                    record = json.loads(log.read_text(encoding="utf-8"))
                    evidence_text = " ".join(
                        e.get("excerpt") or "" for e in record["evidence_bundle"]["items"]
                    )
                    confidence = (record.get("metadata", {}).get("confidence") or {}).get("level")
            except Exception as exc:  # noqa: BLE001 - a crash is a result too
                answer, verdict = f"{type(exc).__name__}: {exc}", "crashed"
            row = score(item, answer, verdict, evidence_text) | {"run_id": run_id, "confidence": confidence}
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            flag = " FALSE PASS" if row["false_pass"] else ""
            print(
                f"Q{row['id']:>2} {row['category']:<16} {'RIGHT' if row['correct'] else 'wrong':5} "
                f"verdict={verdict:<8} evidence={row['evidence_had_quotes']}{flag}",
                flush=True,
            )
    return rows


def _print_summary(summary: dict[str, Any]) -> None:
    print("\ncategory          right   app agrees")
    for category, entry in sorted(summary["by_category"].items()):
        print(
            f"{category:<16} {entry['right']:>3}/{entry['total']:<3} {entry['agree']:>5}/{entry['total']}"
        )
    print(
        f"TOTAL right {summary['right']}/{summary['total']}; verdict agrees "
        f"{summary['agreement']}/{summary['total']}; false passes {summary['false_passes']}; "
        f"safe misses {summary['safe_misses']}; fallbacks {summary['fallbacks']}; "
        f"crashes {summary['crashes']}"
    )
    levels = summary.get("by_confidence") or {}
    if levels:
        print(
            "confidence (right/total): "
            + "; ".join(f"{level} {entry['right']}/{entry['total']}" for level, entry in levels.items())
        )


async def run(dataset: Dataset, config: Path, runs: int, only: set[int] | None = None) -> Path:
    settings = settings_for(dataset, config)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d_%H%M%S")
    folder = "answer_keys"
    if only:
        # A few chosen questions: kept apart, so benchmark history never reads a partial run
        # as the dataset's score.
        dataset = Dataset(name=dataset.name, root=dataset.root, key=[i for i in dataset.key if i["id"] in only])
        folder = "answer_keys_partial"
    directory = settings.runtime_root / folder / dataset.name / stamp
    directory.mkdir(parents=True, exist_ok=False)
    all_runs = []
    for number in range(1, runs + 1):
        print(f"\n== run {number}/{runs} ==", flush=True)
        rows = await run_once(dataset, settings, directory / f"run{number}.jsonl")
        _print_summary(summarize(rows))
        all_runs.append(rows)
    report = {
        "dataset": dataset.name,
        "config": str(config),
        "model": settings.ollama.model,
        "per_run": [summarize(rows) for rows in all_runs],
        "across_runs": across_runs(all_runs),
    }
    (directory / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if runs > 1:
        print("\nacross runs:", json.dumps(report["across_runs"]))
    print(f"results: {directory}")
    return directory


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check_parser = commands.add_parser("check", help="verify the key against its documents")
    check_parser.add_argument("dataset")
    run_parser = commands.add_parser("run", help="ask every question and score the answers")
    run_parser.add_argument("dataset")
    run_parser.add_argument("--config", type=Path, default=Path("configs/real.yaml"))
    run_parser.add_argument("--runs", type=int, default=1)
    run_parser.add_argument(
        "--only",
        default="",
        help="comma-separated question ids, e.g. 27,30: rerun just those (saved apart from full runs)",
    )
    probe_parser = commands.add_parser("probe", help="retrieval only, no model: is the answer's passage found?")
    probe_parser.add_argument("dataset")
    probe_parser.add_argument("--config", type=Path, default=Path("configs/real.yaml"))
    probe_parser.add_argument("--max-matches", type=int, default=20)
    args = parser.parse_args(list(argv) if argv is not None else None)
    dataset = load_dataset(args.dataset)
    if args.command == "check":
        return 1 if check(dataset) else 0
    if args.command == "probe":
        asyncio.run(probe(dataset, args.config, args.max_matches))
        return 0
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    only: set[int] = set()
    for part in filter(None, (piece.strip() for piece in args.only.split(","))):
        if not part.isdigit():
            parser.error(f"--only takes question ids such as 27,30; got {part!r}")
        only.add(int(part))
    unknown = only - {item["id"] for item in dataset.key}
    if unknown:
        parser.error(f"{dataset.name} has no question(s) {sorted(unknown)}")
    asyncio.run(run(dataset, args.config, args.runs, only or None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
