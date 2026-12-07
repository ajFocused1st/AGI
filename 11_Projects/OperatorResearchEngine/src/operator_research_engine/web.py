"""Local web console: ask questions in a browser and watch each run as it happens.

Usage (from 11_Projects/OperatorResearchEngine):
  python -m operator_research_engine.web --config configs/real.yaml [--port 8765] [--no-browser]

The server listens on this computer only (127.0.0.1) and accepts only requests addressed
to it by that name, so no other machine or web page can drive it. It runs one question at
a time; the page itself lives in 17_UI/ResearchConsole.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import re
import webbrowser
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from agi_agent_runtime import ReasoningTier
from agi_contracts import AgentResponse
from agi_knowledge import Library, SourceError
from agi_memory import Conversation, ConversationBook, taught_fact_text
from agi_monitoring import RunLogReader, benchmark_history, dashboard
from agi_tools import ToolInputError
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .dependencies import SharedCaches, build_engine
from .observe import RunObserver
from .runtime import OperatorResearchEngine
from .settings import ProjectSettings, load_settings

MAX_QUESTION_CHARACTERS = 4_000
HISTORY_LIMIT = 40
EXCERPT_CHARACTERS = 1_500
# Lines shown above and below a cited passage in the source viewer.
SOURCE_CONTEXT_LINES = 120
_LOCAL_HOSTS = ("127.0.0.1", "localhost")

EngineFactory = Callable[..., OperatorResearchEngine]


class Console:
    """One engine per reasoning tier, built on first use and shared by all questions."""

    def __init__(self, settings: ProjectSettings, engine_factory: EngineFactory | None = None) -> None:
        self.settings = settings
        self.observer = RunObserver()
        # Every tier's engine uses one embedder and one extractor: their caches are loaded
        # into memory once, not once per tier, and survive a library re-index.
        self.shared = SharedCaches()
        self._factory = engine_factory or functools.partial(build_engine, shared=self.shared)
        self._engines: dict[ReasoningTier, OperatorResearchEngine] = {}
        self._building = asyncio.Lock()
        self.busy = asyncio.Lock()
        # The folders the user approved on the Library page (05_Knowledge), kept beside the logs.
        self.library = Library(
            settings.runtime_root / "library" / "sources.json",
            runtime_root=settings.runtime_root,
            workspace_root=settings.workspace_root,
        )
        # A rebuild after the library changed: reading and indexing new folders takes a while.
        self.indexing: asyncio.Task[OperatorResearchEngine] | None = None
        self.index_error: str | None = None
        # One conversation per browser tab, for follow-up questions; memory only.
        self.conversations = ConversationBook()
        # Run-log summaries for the monitoring page, cached between requests.
        self.run_logs = RunLogReader(settings.runtime_root / "logs")

    async def engine(self, tier: ReasoningTier | None = None) -> OperatorResearchEngine:
        tier = tier or self.settings.reasoning_tier
        async with self._building:
            if tier not in self._engines:
                settings = self.settings.model_copy(update={"reasoning_tier": tier})
                library = tuple(self.library.enabled())
                extra = {"library": library} if library else {}
                # Building warms the search index, which reads files: keep it off the event loop.
                self._engines[tier] = await asyncio.to_thread(
                    self._factory, settings, observer=self.observer, **extra
                )
            return self._engines[tier]

    async def reindex(self) -> None:
        """Drop the built engines and build the default one again, in the background.

        Called after a library change or a refresh: the next engine reads the folders as
        they are now (new and changed files are read and embedded; cached ones are reused).
        A question already running keeps the engine it started with.
        """

        async with self._building:
            self._engines.clear()
        self.index_error = None

        async def build() -> OperatorResearchEngine:
            try:
                return await self.engine()
            except Exception as exc:  # shown on the Library page instead of failing silently
                self.index_error = f"{type(exc).__name__}: {exc}"[:500]
                raise

        self.indexing = asyncio.create_task(build())

    @property
    def is_indexing(self) -> bool:
        return self.indexing is not None and not self.indexing.done()

    @property
    def logs(self) -> Path:
        return self.settings.runtime_root / "logs"

    def record(self, run_id: str) -> dict[str, Any] | None:
        try:
            UUID(run_id)  # also keeps the path inside the logs folder
        except ValueError:
            return None
        path = self.logs / run_id / "run.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))


def run_payload(response: dict[str, Any], record: dict[str, Any] | None) -> dict[str, Any]:
    """What the page shows for one run, from the response and (when saved) its run record."""

    record = record or {}
    evaluation = response.get("evaluation") or record.get("evaluation") or {}
    cited = {citation.get("evidence_id") for citation in response.get("citations") or []}
    evidence = []
    for item in response.get("evidence") or []:
        metadata = item.get("metadata") or {}
        evidence.append(
            {
                "id": item.get("evidence_id"),
                "source": item.get("source_path"),
                "locator": item.get("locator"),
                "excerpt": (item.get("excerpt") or "")[:EXCERPT_CHARACTERS],
                "tool": metadata.get("retrieval_tool"),
                "source_type": metadata.get("source_type", "document"),
                "cited": item.get("evidence_id") in cited,
                **_openable(item, metadata),
            }
        )
    usage = record.get("usage") or {}
    return {
        "run_id": str(response.get("run_id", "")),
        "goal": (record.get("request") or {}).get("goal"),
        "asked_as": ((record.get("request") or {}).get("metadata") or {}).get("asked_as"),
        "answer": response.get("answer", ""),
        "status": response.get("status"),
        "verdict": evaluation.get("verdict"),
        "checks": [
            {
                "name": check.get("name"),
                "passed": check.get("passed"),
                "critical": check.get("critical"),
                "details": check.get("details"),
            }
            for check in evaluation.get("rule_based_checks") or []
        ],
        "evidence": evidence,
        "citations": [
            {"evidence_id": c.get("evidence_id"), "label": c.get("label")}
            for c in response.get("citations") or []
        ],
        "tools": [
            {"tool": r.get("tool_name"), "ok": r.get("success"), "ms": r.get("duration_ms")}
            for r in record.get("tool_results") or []
        ],
        "model": record.get("model_id"),
        "profile": (record.get("profile") or {}).get("id"),
        "answer_source": record.get("answer_source"),
        "confidence": (record.get("metadata") or {}).get("confidence"),
        "duration_ms": record.get("duration_ms"),
        "tokens": usage.get("total_tokens"),
        "started_at": record.get("started_at"),
    }


def _profile_id(path: Path) -> str:
    """The id line of an agent profile file ("id: researcher-real")."""

    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("id:"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return ""


def _history(console: Console, limit: int) -> list[dict[str, Any]]:
    if not console.logs.is_dir():
        return []
    folders = sorted(
        (path for path in console.logs.iterdir() if (path / "run.json").is_file()),
        key=lambda path: (path / "run.json").stat().st_mtime,
        reverse=True,
    )[:limit]
    rows = []
    for folder in folders:
        try:
            record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rows.append(
            {
                "run_id": record.get("run_id"),
                "goal": ((record.get("request") or {}).get("goal") or "")[:240],
                "verdict": (record.get("evaluation") or {}).get("verdict"),
                "started_at": record.get("started_at"),
                "duration_ms": record.get("duration_ms"),
                "profile": (record.get("profile") or {}).get("id"),
            }
        )
    return rows


def _documents(settings: ProjectSettings, limit: int = 400) -> list[dict[str, Any]]:
    files = []
    for root in settings.document_roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and len(files) < limit:
                files.append(
                    {
                        "name": path.relative_to(root).as_posix(),
                        "type": path.suffix.lstrip(".").lower() or "file",
                        "bytes": path.stat().st_size,
                    }
                )
    return files


MAX_LISTED_FILES = 300


async def _engine_or_none(console: Console) -> object | None:
    """The default engine, or None when it cannot be built (the Library page says why)."""

    try:
        return await console.engine()
    except Exception as exc:  # noqa: BLE001 - a broken folder must not take the page down
        console.index_error = f"{type(exc).__name__}: {exc}"[:500]
        return None


def _library_report(console: Console, engine: object | None) -> dict[str, Any]:
    """Every document folder: where it came from, whether it is on, what was read and skipped."""

    from .runtime import _SKIP_REASONS  # noqa: PLC0415 - shared wording with the command line

    inventory: dict[str, dict[str, list]] = getattr(engine, "inventory", {}) or {}
    built = {folder["label"]: folder for folder in getattr(engine, "folders", ())}
    rows: list[dict[str, Any]] = []

    def row(label: str, name: str, path: str, origin: str, enabled: bool, added_at: str = "") -> dict[str, Any]:
        entry = inventory.get(label) if enabled else None
        read = sorted(entry["read"]) if entry else []
        skipped = [
            {"name": item.relative_path, "reason": _SKIP_REASONS.get(item.reason, item.reason)}
            for item in (entry["skipped"] if entry else [])
        ]
        return {
            "label": label,
            "name": name,
            "path": path,
            "origin": origin,
            "enabled": enabled,
            "available": Path(path).is_dir(),
            "indexed": entry is not None,
            "added_at": added_at,
            "read_count": len(read),
            "read": read[:MAX_LISTED_FILES],
            "skipped": skipped[:MAX_LISTED_FILES],
        }

    for label, folder in built.items():
        if folder.get("origin") == "config":
            rows.append(row(label, folder["name"], folder["path"], "config", True))
    for source in console.library.sources():
        rows.append(row(source.label, source.name, source.path, "library", source.enabled, source.added_at))
    return {
        "folders": rows,
        "indexing": console.is_indexing,
        "error": console.index_error,
        "built_at": getattr(engine, "built_at", None),
    }


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


def _memory_status(engine: object) -> dict[str, object]:
    """Whether verified-findings memory is on, and how many findings it holds."""

    if not getattr(engine, "memory_enabled", False):
        return {"enabled": False, "findings": 0, "facts": 0}
    try:
        count = engine.memory.count()  # type: ignore[attr-defined]
        facts = len(engine.facts())  # type: ignore[attr-defined]
    except Exception:  # an unreadable memory file must not break the status call
        count = facts = 0
    return {"enabled": True, "findings": count, "facts": facts}


def _same_origin(request: Request) -> bool:
    """False for requests another web page made: they must not teach, forget or ask.

    Browsers mark such requests (Sec-Fetch-Site, Origin); the page's own requests and
    non-browser clients pass.
    """

    site = request.headers.get("sec-fetch-site")
    if site and site not in {"same-origin", "none"}:
        return False
    origin = request.headers.get("origin")
    if origin:
        host = request.headers.get("host", "")
        return origin in {f"http://{host}", f"https://{host}"}
    return True


def _fact_json(fact: object) -> dict[str, object]:
    return {
        "id": fact.fact_id,  # type: ignore[attr-defined]
        "text": fact.text,  # type: ignore[attr-defined]
        "created_at": fact.created_at.isoformat(),  # type: ignore[attr-defined]
    }


def create_app(console: Console, static_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="Research Console", docs_url=None, redoc_url=None, openapi_url=None)
    # Refuses requests addressed to any other host name, so a web page cannot reach the
    # console through a look-alike domain that points at this computer.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(_LOCAL_HOSTS) + ["testserver"])

    @app.get("/api/status")
    async def status() -> JSONResponse:
        settings = console.settings
        engine = await console.engine()
        provider = settings.model_provider
        model = settings.ollama.model if provider == "ollama" else settings.runpod.model
        return JSONResponse(
            {
                "model": model,
                "provider": provider,
                "tier": settings.reasoning_tier.value,
                "tiers": [tier.value for tier in ReasoningTier],
                "embedding_model": settings.retrieval.embedding_model,
                "roots": [str(path) for path in settings.document_roots],
                "documents": _documents(settings),
                # For the "search only" picker beside the question box.
                "folders": [
                    {"label": folder["label"], "name": folder["name"]}
                    for folder in getattr(engine, "folders", ())
                ],
                "unreadable": [
                    {"name": item.relative_path, "reason": item.reason}
                    for item in engine.unreadable_files
                ],
                "busy": console.busy.locked(),
                "web": bool(getattr(engine, "web_enabled", False)),
                "memory": _memory_status(engine),
            }
        )

    @app.get("/api/monitoring")
    async def monitoring(
        days: int | None = Query(default=30, ge=1, le=3650),
        scope: str = Query(default="mine", pattern="^(mine|benchmarks|all)$"),
    ) -> JSONResponse:
        """The monitoring dashboard: runs in the range and scope, plus benchmark history."""

        since = datetime.now(UTC) - timedelta(days=days) if days else None
        runs = await asyncio.to_thread(console.run_logs.recent, since)
        own = {_profile_id(console.settings.profile_path)}
        report = dashboard(runs, days=days, own_profiles=own, scope=scope)
        report["own_profile"] = sorted(own)
        report["benchmarks"] = await asyncio.to_thread(
            benchmark_history, console.settings.runtime_root / "answer_keys"
        )
        return JSONResponse(report)

    @app.get("/api/history")
    async def history(limit: int = Query(default=HISTORY_LIMIT, ge=1, le=200)) -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(_history, console, limit))

    @app.get("/api/runs/{run_id}")
    async def run(run_id: str) -> JSONResponse:
        record = await asyncio.to_thread(console.record, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="no saved run with that id")
        return JSONResponse(run_payload(record.get("response") or {}, record))

    @app.get("/api/facts")
    async def facts() -> JSONResponse:
        engine = await console.engine()
        return JSONResponse([_fact_json(fact) for fact in getattr(engine, "facts", list)()])

    @app.delete("/api/facts/{fact_id}")
    async def forget_fact(fact_id: int, request: Request) -> JSONResponse:
        if not _same_origin(request):
            raise HTTPException(status_code=403, detail="only this console may change its memory")
        engine = await console.engine()
        if not engine.forget_fact(fact_id):
            raise HTTPException(status_code=404, detail="no such fact")
        return JSONResponse({"forgotten": fact_id})

    @app.get("/api/library")
    async def library() -> JSONResponse:
        engine = None if console.is_indexing else await _engine_or_none(console)
        return JSONResponse(_library_report(console, engine))

    @app.post("/api/library")
    async def add_folder(
        request: Request,
        name: str = Body(default="", max_length=120),
        path: str = Body(min_length=1, max_length=1000),
    ) -> JSONResponse:
        if not _same_origin(request):
            raise HTTPException(status_code=403, detail="only this console may change the library")
        try:
            source = await asyncio.to_thread(
                console.library.add, name, path, other_roots=console.settings.document_roots
            )
        except SourceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        await console.reindex()
        return JSONResponse({"added": source.label, "indexing": True})

    @app.patch("/api/library/{label}")
    async def switch_folder(label: str, request: Request, enabled: bool = Body(embed=True)) -> JSONResponse:
        if not _same_origin(request):
            raise HTTPException(status_code=403, detail="only this console may change the library")
        try:
            await asyncio.to_thread(console.library.set_enabled, label, enabled)
        except SourceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        await console.reindex()
        return JSONResponse({"label": label, "enabled": enabled, "indexing": True})

    @app.delete("/api/library/{label}")
    async def remove_folder(label: str, request: Request) -> JSONResponse:
        if not _same_origin(request):
            raise HTTPException(status_code=403, detail="only this console may change the library")
        try:
            await asyncio.to_thread(console.library.remove, label)
        except SourceError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        await console.reindex()
        return JSONResponse({"removed": label, "indexing": True})

    @app.post("/api/library/refresh")
    async def refresh_library(request: Request) -> JSONResponse:
        """Read every folder again: picks up new, changed and removed files."""

        if not _same_origin(request):
            raise HTTPException(status_code=403, detail="only this console may refresh the library")
        await console.reindex()
        return JSONResponse({"indexing": True})

    @app.get("/api/source/file")
    async def source_file(request: Request, id: str = Query(min_length=3, max_length=1024)) -> FileResponse:
        """A cited file itself, through the reader's root and path checks.

        A PDF opens in the browser (the page adds "#page=N"); any other file is sent as
        a download, so a document's own HTML or script never runs inside the console.
        Another website cannot link, frame or embed it (it could probe which files exist).
        """

        if not _same_origin(request):
            raise HTTPException(status_code=403, detail="cited files open only from this console")
        path = await _cited_file(console, id)
        inline = path.suffix.casefold() == ".pdf"
        return FileResponse(
            path,
            filename=path.name,
            content_disposition_type="inline" if inline else "attachment",
            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
        )

    @app.get("/api/source/text")
    async def source_text(
        request: Request,
        id: str = Query(min_length=3, max_length=1024),
        start: int = Query(default=1, ge=1),
        end: int | None = Query(default=None, ge=1),
    ) -> JSONResponse:
        """The text the search read from a cited file, around the cited lines."""

        if not _same_origin(request):
            raise HTTPException(status_code=403, detail="cited files open only from this console")
        engine = await console.engine()
        label, relative = _split_source_id(id)
        if getattr(engine, "reader", None) is None:
            raise HTTPException(status_code=404, detail="no documents are configured")
        try:
            _, _, content, _ = await asyncio.to_thread(engine.reader.full_text, label, relative)
        except (ToolInputError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="file is unavailable") from exc
        lines = content.splitlines()
        end = max(end or start, start)
        first = max(1, start - SOURCE_CONTEXT_LINES)
        last = min(len(lines), end + SOURCE_CONTEXT_LINES)
        return JSONResponse(
            {
                "id": id,
                "name": relative.rsplit("/", 1)[-1],
                "path": relative,
                "pdf": relative.casefold().endswith(".pdf"),
                "total_lines": len(lines),
                "first_line": first,
                "lines": lines[first - 1 : last],
                "start": start,
                "end": end,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/ask")
    async def ask(
        request: Request,
        q: str = Query(min_length=1, max_length=MAX_QUESTION_CHARACTERS),
        tier: ReasoningTier | None = None,
        conversation: str | None = Query(default=None, max_length=64),
        folder: str | None = Query(default=None, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"),
    ) -> StreamingResponse:
        question = q.strip()
        if not question:
            raise HTTPException(status_code=422, detail="the question is empty")
        if not _same_origin(request):
            raise HTTPException(status_code=403, detail="questions must come from this console")
        thread: Conversation | None = None
        if conversation:
            try:
                thread = console.conversations.get(str(UUID(conversation)))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="conversation must be a UUID") from exc
        return StreamingResponse(
            _ask_stream(console, question, tier, thread, folder),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    folder = static_dir or console.settings.workspace_root / "17_UI" / "ResearchConsole"
    if folder.is_dir():
        app.mount("/", StaticFiles(directory=folder, html=True), name="console")
    return app


_OPENABLE_TOOLS = {"read_only_file_search", "read_only_file_reader", "memory_recall"}
_PAGE_LOCATOR = re.compile(r"^pages? (\d+)")


def _openable(item: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    """Where a document passage sits, so the page can open its file there.

    Only passages read from a document in an approved folder qualify (found by the
    search or reader, or recalled from memory); web results, calculations and taught
    facts have no file to open.
    """

    # The evidence id may be rewritten for unusual file names ("Q-04 (draft).xlsx"); its
    # folder label is not, and the real path is kept in the metadata.
    label = str(item.get("source_id") or "").partition(":")[0]
    relative = str(metadata.get("relative_path") or "")
    if (
        metadata.get("retrieval_tool") not in _OPENABLE_TOOLS
        or metadata.get("source_type", "document") != "document"
        or not label
        or not relative
    ):
        return {}
    try:
        start = int(metadata.get("line_start") or 1)
        end = int(metadata.get("line_end") or start)
    except (TypeError, ValueError):
        start = end = 1
    page = _PAGE_LOCATOR.match(str(item.get("locator") or ""))
    return {
        "open": {
            "id": f"{label}:{relative}",
            "start": start,
            "end": max(end, start),
            "page": int(page.group(1)) if page else None,
        }
    }


def _split_source_id(source_id: str) -> tuple[str, str]:
    """ "documents1:reports/q3.pdf" -> ("documents1", "reports/q3.pdf")."""

    label, _, relative = source_id.partition(":")
    if not label or not relative:
        raise HTTPException(status_code=404, detail="file is unavailable")
    return label, relative


async def _cited_file(console: Console, source_id: str) -> Path:
    engine = await console.engine()
    label, relative = _split_source_id(source_id)
    if getattr(engine, "reader", None) is None:
        raise HTTPException(status_code=404, detail="no documents are configured")
    try:
        return await asyncio.to_thread(engine.reader.original_file, label, relative)
    except (ToolInputError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="file is unavailable") from exc


async def _ask_stream(
    console: Console,
    question: str,
    tier: ReasoningTier | None,
    conversation: Conversation | None = None,
    folder: str | None = None,
) -> AsyncIterator[str]:
    if console.busy.locked():
        yield _sse({"type": "waiting", "message": "Another question is running; yours is next."})
    async with console.busy:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        task: asyncio.Task[AgentResponse] | None = None
        try:
            fact = taught_fact_text(question)
            if fact is not None:
                # "remember that ..." teaches a fact; nothing is researched.
                engine = await console.engine(tier)
                try:
                    stored = engine.teach(fact)
                except ValueError as exc:
                    yield _sse({"type": "error", "message": str(exc)})
                else:
                    yield _sse({"type": "taught", "fact": _fact_json(stored)})
                return
            yield _sse({"type": "start", "question": question, "tier": (tier or console.settings.reasoning_tier).value})
            engine = await console.engine(tier)
            console.observer.attach(queue.put_nowait)

            # "Search only this folder": checked against the folders this engine reads.
            if folder is not None and folder not in {item["label"] for item in getattr(engine, "folders", ())}:
                yield _sse({"type": "error", "message": f"no document folder labelled {folder!r}"})
                return
            scoped = {"scope": folder} if folder is not None else {}

            async def answer() -> AgentResponse:
                # A follow-up ("and the South site?") is first made to stand alone.
                resolve = getattr(engine, "resolve", None)
                resolved = await resolve(question, conversation) if resolve else question
                if resolved != " ".join(question.split()):
                    queue.put_nowait({"type": "resolved", "question": resolved})
                    response = await engine.research(resolved, asked_as=question, **scoped)
                else:
                    response = await engine.research(resolved, **scoped)
                if conversation is not None:
                    conversation.add(resolved, response.answer)
                return response

            task = asyncio.create_task(answer())
            while True:
                getter = asyncio.ensure_future(queue.get())
                done, _ = await asyncio.wait({task, getter}, return_when=asyncio.FIRST_COMPLETED)
                if getter in done:
                    yield _sse(getter.result())
                else:
                    getter.cancel()
                if task in done:
                    break
            console.observer.attach(None)
            while not queue.empty():
                yield _sse(queue.get_nowait())
            response = task.result()
            record = await asyncio.to_thread(console.record, str(response.run_id))
            yield _sse({"type": "result", **run_payload(response.model_dump(mode="json"), record)})
        except Exception as exc:  # noqa: BLE001 - the page shows the failure instead of hanging
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"[:500]})
        finally:
            console.observer.attach(None)
            if task is not None and not task.done():
                task.cancel()  # the page was closed: stop using the model


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Open the research console in a browser.")
    parser.add_argument("--config", help="Path to a project YAML configuration")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window")
    arguments = parser.parse_args(list(argv) if argv is not None else None)

    import uvicorn  # noqa: PLC0415 - only needed to serve, not to test

    console = Console(load_settings(arguments.config))
    app = create_app(console)
    url = f"http://127.0.0.1:{arguments.port}/"
    print(f"Research console: {url}  (Ctrl+C to stop)", flush=True)
    if not arguments.no_browser:
        webbrowser.open(url)
    uvicorn.run(app, host="127.0.0.1", port=arguments.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
