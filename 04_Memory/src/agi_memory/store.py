"""A local SQLite store of verified findings (questions whose answers passed grading,
with the exact passages those answers cited) and of facts the user taught directly.

Memory keeps evidence, never conclusions. A remembered passage is only offered again
after it is re-checked (see :mod:`agi_memory.recall`), and the answer it once supported
is stored for display only: it is never shown to a model as a fact.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1
MAX_PASSAGES_PER_FINDING = 12
MAX_EXCERPT_CHARS = 4096
MAX_SCANNED_FINDINGS = 5000
MAX_FACT_CHARS = 500
MAX_FACTS = 1000
# "remember that my main site is North", "remember: the depot opens at 7".
_TEACHING = re.compile(
    r"^\s*(?:please\s+)?remember(?:\s+that)?\s*[:,-]?\s+(?P<fact>\S.*)$", re.IGNORECASE | re.DOTALL
)

_WORD = re.compile(r"[a-z0-9][a-z0-9'_-]*")
# Words that carry no subject: questions sharing only these are not related.
_STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be been before being
    below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers him his how i if in into is it its just
    me more most my no nor not now of off on once only or other our out over own same she
    should so some such than that the their them then there these they this those through
    to too under until up very was we were what when where which while who whom why will
    with would you your please tell show give find list state say says said much many
    document documents file files sources source according""".split()
)


def content_terms(text: str) -> set[str]:
    """Lower-case words of three or more characters that are not stopwords."""

    terms: set[str] = set()
    for word in _WORD.findall(text.casefold()):
        word = word.strip("'_-")
        if len(word) < 3 or word in _STOPWORDS:
            continue
        terms.add(_fold(word))
    return terms


def _fold(word: str) -> str:
    """A light ending fold, so "tanks"/"tank" and "seating"/"seated"/"seat" meet."""

    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 5 and word.endswith("ed") and not word.endswith("eed"):
        return word[:-2]
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


@dataclass(frozen=True)
class RememberedPassage:
    source_type: str  # "document" or "web"
    source_id: str
    source_path: str  # a document's path inside its root, or a web page address
    excerpt: str
    source_hash: str  # the whole file's SHA-256 for documents; the result's hash for web
    retrieval_tool: str
    retrieved_at: datetime
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TaughtFact:
    fact_id: int
    text: str
    created_at: datetime


def taught_fact_text(message: str) -> str | None:
    """The fact in "remember that ...", or None when the message is not teaching.

    A question ("remember what the North tank holds?") is not teaching.
    """

    match = _TEACHING.match(message.strip())
    if match is None:
        return None
    fact = " ".join(match.group("fact").split()).strip()
    if not fact or fact.endswith("?"):
        return None
    return fact[:MAX_FACT_CHARS]


@dataclass(frozen=True)
class Finding:
    finding_id: int
    question: str
    answer: str
    run_id: str
    created_at: datetime
    passages: tuple[RememberedPassage, ...]


class FindingStore:
    """Thread-safe; one connection per call, so the console's worker threads can share it."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS findings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    run_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS passages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    finding_id INTEGER NOT NULL REFERENCES findings(id) ON DELETE CASCADE,
                    source_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    excerpt TEXT NOT NULL,
                    source_hash TEXT NOT NULL,
                    retrieval_tool TEXT NOT NULL,
                    retrieved_at TEXT NOT NULL,
                    metadata TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS passages_by_finding ON passages(finding_id);
                CREATE TABLE IF NOT EXISTS taught_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            connection.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    @property
    def path(self) -> Path:
        return self._path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A connection that commits on success and is always closed (Windows keeps files
        locked while a connection is open)."""

        connection = sqlite3.connect(self._path, timeout=10)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def remember(
        self,
        *,
        question: str,
        answer: str,
        run_id: str,
        passages: Iterable[RememberedPassage],
        now: datetime | None = None,
    ) -> int | None:
        """Store one verified finding; returns its id, or None if nothing was worth keeping."""

        kept = [item for item in passages if item.excerpt.strip()][:MAX_PASSAGES_PER_FINDING]
        question = " ".join(question.split())
        if not kept or not question:
            return None
        stamp = (now or datetime.now(UTC)).isoformat()
        with self._lock, self._connect() as connection:
            existing = connection.execute("SELECT id FROM findings WHERE run_id = ?", (run_id,)).fetchone()
            if existing:
                return int(existing[0])
            cursor = connection.execute(
                "INSERT INTO findings (question, answer, run_id, created_at) VALUES (?, ?, ?, ?)",
                (question[:2000], answer[:8000], run_id, stamp),
            )
            finding_id = int(cursor.lastrowid)
            connection.executemany(
                """INSERT INTO passages (finding_id, source_type, source_id, source_path, excerpt,
                   source_hash, retrieval_tool, retrieved_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        finding_id,
                        item.source_type,
                        item.source_id,
                        item.source_path[:2000],
                        item.excerpt[:MAX_EXCERPT_CHARS],
                        item.source_hash,
                        item.retrieval_tool,
                        item.retrieved_at.isoformat(),
                        json.dumps(item.metadata, ensure_ascii=False, default=str),
                    )
                    for item in kept
                ],
            )
            return finding_id

    def related(self, question: str, *, limit: int = 3, minimum_overlap: float = 0.6) -> list[Finding]:
        """Past findings about the same subject as this question.

        Most of the new question's subject words must appear in the past question or in
        the passages that answered it, and at least one in the past question itself. So
        "What is the seating capacity of the Morrow Bell?" finds "How many seated places
        does the Morrow Bell have?" (its passage mentions capacity), while a question that
        merely shares a word or two is left out. A loose match costs little: recalled
        passages are re-checked and the answer is graded against them like any evidence.
        """

        wanted = content_terms(question)
        if not wanted:
            return []
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """SELECT f.id, f.question, f.answer, f.run_id, f.created_at,
                          COALESCE(group_concat(p.excerpt, ' '), '')
                   FROM findings f LEFT JOIN passages p ON p.finding_id = f.id
                   GROUP BY f.id ORDER BY f.id DESC LIMIT ?""",
                (MAX_SCANNED_FINDINGS,),
            ).fetchall()
            scored: list[tuple[float, int, int, tuple]] = []
            for row in rows:
                asked = wanted & content_terms(row[1])
                covered = wanted & (content_terms(row[1]) | content_terms(row[5]))
                score = len(covered) / len(wanted)
                if asked and len(covered) >= min(2, len(wanted)) and score >= minimum_overlap:
                    scored.append((score, len(asked), int(row[0]), row))
            scored.sort(key=lambda item: (-item[0], -item[1], -item[2]))
            findings: list[Finding] = []
            for _, _, finding_id, row in scored[:limit]:
                passages = connection.execute(
                    """SELECT source_type, source_id, source_path, excerpt, source_hash,
                       retrieval_tool, retrieved_at, metadata FROM passages
                       WHERE finding_id = ? ORDER BY id""",
                    (finding_id,),
                ).fetchall()
                findings.append(
                    Finding(
                        finding_id=finding_id,
                        question=row[1],
                        answer=row[2],
                        run_id=row[3],
                        created_at=datetime.fromisoformat(row[4]),
                        passages=tuple(
                            RememberedPassage(
                                source_type=item[0],
                                source_id=item[1],
                                source_path=item[2],
                                excerpt=item[3],
                                source_hash=item[4],
                                retrieval_tool=item[5],
                                retrieved_at=datetime.fromisoformat(item[6]),
                                metadata=_json_object(item[7]),
                            )
                            for item in passages
                        ),
                    )
                )
            return findings

    def count(self) -> int:
        with self._lock, self._connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM findings").fetchone()[0])

    def recent(self, limit: int = 50) -> list[dict[str, object]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """SELECT f.id, f.question, f.run_id, f.created_at, COUNT(p.id)
                   FROM findings f LEFT JOIN passages p ON p.finding_id = f.id
                   GROUP BY f.id ORDER BY f.id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            {"id": row[0], "question": row[1], "run_id": row[2], "created_at": row[3], "passages": row[4]}
            for row in rows
        ]

    def teach(self, text: str, *, now: datetime | None = None) -> TaughtFact:
        """Store a fact the user stated; the same text twice is stored once."""

        text = " ".join(text.split())[:MAX_FACT_CHARS]
        if not text:
            raise ValueError("a fact needs some text")
        stamp = now or datetime.now(UTC)
        with self._lock, self._connect() as connection:
            existing = connection.execute(
                "SELECT id, text, created_at FROM taught_facts WHERE text = ?", (text,)
            ).fetchone()
            if existing:
                return TaughtFact(int(existing[0]), existing[1], datetime.fromisoformat(existing[2]))
            if connection.execute("SELECT COUNT(*) FROM taught_facts").fetchone()[0] >= MAX_FACTS:
                raise ValueError(f"memory already holds {MAX_FACTS} taught facts; forget some first")
            cursor = connection.execute(
                "INSERT INTO taught_facts (text, created_at) VALUES (?, ?)", (text, stamp.isoformat())
            )
            return TaughtFact(int(cursor.lastrowid), text, stamp)

    def facts(self) -> list[TaughtFact]:
        with self._lock, self._connect() as connection:
            rows = connection.execute("SELECT id, text, created_at FROM taught_facts ORDER BY id").fetchall()
        return [TaughtFact(int(row[0]), row[1], datetime.fromisoformat(row[2])) for row in rows]

    def forget_fact(self, fact_id: int) -> bool:
        with self._lock, self._connect() as connection:
            return connection.execute("DELETE FROM taught_facts WHERE id = ?", (fact_id,)).rowcount > 0

    def related_facts(self, question: str, *, limit: int = 5) -> list[TaughtFact]:
        """Taught facts about this question's subject: most of the fact's subject words, or
        at least two of them, appear in the question."""

        wanted = content_terms(question)
        scored: list[tuple[float, int, TaughtFact]] = []
        for fact in self.facts():
            terms = content_terms(fact.text)
            shared = len(wanted & terms)
            if terms and (shared >= 2 or shared / len(terms) >= 0.5) and shared:
                scored.append((shared / len(terms), shared, fact))
        scored.sort(key=lambda item: (-item[0], -item[1], -item[2].fact_id))
        return [fact for _, _, fact in scored[:limit]]

    def forget(self, finding_id: int) -> bool:
        with self._lock, self._connect() as connection:
            return connection.execute("DELETE FROM findings WHERE id = ?", (finding_id,)).rowcount > 0


def _json_object(text: str) -> dict[str, object]:
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}
