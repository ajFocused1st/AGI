"""Build the unseen FinanceBench answer key outside the repo.

FinanceBench (Patronus AI, 2023; CC BY-NC 4.0): questions about real SEC filings, written and
answered by financial analysts. This keeps the questions with a single numeric answer, so the
answer-key runner can grade them without a human, and writes a dataset to
<runtime>/external_datasets/financebench_v1/ (never into Git, so the answers stay unseen).

Download first (into its own folder):
  data/financebench_open_source.jsonl and pdfs/<doc_name>.pdf from
  https://github.com/patronus-ai/financebench

Run:
  python 10_Benchmarks/Runners/External/build_financebench.py <download folder>

Then, from 11_Projects/OperatorResearchEngine:
  python -m operator_research_engine.answer_key check financebench_v1
  python -m operator_research_engine.answer_key run financebench_v1

Rule: nobody tuning the engine reads this key or tunes against its questions. Only scores go
into Git.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE / "11_Projects" / "OperatorResearchEngine" / "src"))

from operator_research_engine.settings import default_runtime_root  # noqa: E402

NAME = "financebench_v1"
NUMERIC = re.compile(r"^\s*(-)?\$?(-)?([\d,]+(?:\.\d+)?)\s*%?\s*(million|billion)?\s*$", re.IGNORECASE)

PROFILE = """id: researcher-financebench
description: Answers the unseen FinanceBench questions from the filings, read-only.
model: local-default
allowed_tools:
  - calculator
  - read_only_file_search
  - read_only_file_reader
  - table_calculate
permissions:
  - calculator.execute
  - filesystem.search.readonly
  - filesystem.read.readonly
allowed_document_roots:
  - {documents}
max_steps: 8
max_tool_calls: 8
approval_policy:
  default_requires_human_approval: false
  tools_requiring_approval: []
  risk_levels_requiring_approval:
    - high
    - critical
"""


def numeric_value(answer: str) -> float | None:
    match = NUMERIC.match(answer)
    if not match:
        return None
    sign = -1.0 if (match.group(1) or match.group(2)) else 1.0
    return sign * float(match.group(3).replace(",", ""))


def build(download: Path, target: Path) -> tuple[int, int]:
    rows = [
        json.loads(line)
        for line in (download / "financebench_open_source.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    items = []
    for row in rows:
        number = numeric_value(row["answer"])
        if number is None:
            continue
        items.append(
            {
                "id": len(items) + 1,
                "category": row.get("question_type") or "metric",
                "question": row["question"],
                "answer": row["answer"],
                "number": number,
                "document": f"{row['doc_name']}.pdf",
                "pages": [e.get("evidence_page_num") for e in row.get("evidence") or []],
                "financebench_id": row["financebench_id"],
                "not_in_documents": False,
            }
        )
    documents = target / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    for name in sorted({item["document"] for item in items}):
        shutil.copyfile(download / "pdfs" / name, documents / name)
    (target / "answer_key.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8"
    )
    (target / "profile.yaml").write_text(
        PROFILE.format(documents=json.dumps(str(documents.resolve()))), encoding="utf-8"
    )
    (target / "SOURCE.md").write_text(
        "FinanceBench open-source sample (Patronus AI, 2023), CC BY-NC 4.0.\n"
        "https://github.com/patronus-ai/financebench\n"
        f"Kept: the {len(items)} questions with a single numeric answer. Unseen set: do not tune on it.\n",
        encoding="utf-8",
    )
    return len(items), len(list(documents.glob("*.pdf")))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    questions, files = build(Path(sys.argv[1]), default_runtime_root(WORKSPACE) / "external_datasets" / NAME)
    print(f"{NAME}: {questions} questions over {files} documents")
