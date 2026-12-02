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
import json
import webbrowser
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from agi_agent_runtime import ReasoningTier
from agi_contracts import AgentResponse
from agi_memory import Conversation, ConversationBook, taught_fact_text
from agi_monitoring import RunLogReader, benchmark_history, dashboard
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .dependencies import build_engine
from .observe import RunObserver
from .runtime import OperatorResearchEngine
from .settings import ProjectSettings, load_settings

MAX_QUESTION_CHARACTERS = 4_000
HISTORY_LIMIT = 40
EXCERPT_CHARACTERS = 1_500
_LOCAL_HOSTS = ("127.0.0.1", "localhost")

EngineFactory = Callable[..., OperatorResearchEngine]


class Console:
    """One engine per reasoning tier, built on first use and shared by all questions."""

    def __init__(self, settings: ProjectSettings, engine_factory: EngineFactory = build_engine) -> None:
        self.settings = settings
        self.observer = RunObserver()
        self._factory = engine_factory
        self._engines: dict[ReasoningTier, OperatorResearchEngine] = {}
        self._building = asyncio.Lock()
        self.busy = asyncio.Lock()
        # One conversation per browser tab, for follow-up questions; memory only.
        self.conversations = ConversationBook()
        # Run-log summaries for the monitoring page, cached between requests.
        self.run_logs = RunLogReader(settings.runtime_root / "logs")

    async def engine(self, tier: ReasoningTier | None = None) -> OperatorResearchEngine:
        tier = tier or self.settings.reasoning_tier
        async with self._building:
            if tier not in self._engines:
                settings = self.settings.model_copy(update={"reasoning_tier": tier})
                # Building warms the search index, which reads files: keep it off the event loop.
                self._engines[tier] = await asyncio.to_thread(
                    self._factory, settings, observer=self.observer
                )
            return self._engines[tier]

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

    @app.get("/api/ask")
    async def ask(
        request: Request,
        q: str = Query(min_length=1, max_length=MAX_QUESTION_CHARACTERS),
        tier: ReasoningTier | None = None,
        conversation: str | None = Query(default=None, max_length=64),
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
            _ask_stream(console, question, tier, thread),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    folder = static_dir or console.settings.workspace_root / "17_UI" / "ResearchConsole"
    if folder.is_dir():
        app.mount("/", StaticFiles(directory=folder, html=True), name="console")
    return app


async def _ask_stream(
    console: Console,
    question: str,
    tier: ReasoningTier | None,
    conversation: Conversation | None = None,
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

            async def answer() -> AgentResponse:
                # A follow-up ("and the South site?") is first made to stand alone.
                resolve = getattr(engine, "resolve", None)
                resolved = await resolve(question, conversation) if resolve else question
                if resolved != " ".join(question.split()):
                    queue.put_nowait({"type": "resolved", "question": resolved})
                    response = await engine.research(resolved, asked_as=question)
                else:
                    response = await engine.research(resolved)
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
