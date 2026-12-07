"""The browser console streams a run's progress and result, and serves saved runs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from agi_contracts import AgentResponse, RunStatus

from operator_research_engine.settings import OllamaSettings, ProjectSettings

from fastapi.testclient import TestClient

from operator_research_engine.web import Console, create_app, run_payload


class _FakeEngine:
    unreadable_files = ()

    def __init__(self, observer, runtime_root: Path) -> None:
        self._observer = observer
        self._runtime_root = runtime_root
        self._facts: dict[int, object] = {}

    def teach(self, text: str):
        from datetime import UTC, datetime

        from agi_memory import TaughtFact

        fact = TaughtFact(len(self._facts) + 1, text, datetime.now(UTC))
        self._facts[fact.fact_id] = fact
        return fact

    def facts(self) -> list:
        return list(self._facts.values())

    def forget_fact(self, fact_id: int) -> bool:
        return self._facts.pop(fact_id, None) is not None

    async def resolve(self, question: str, conversation) -> str:
        if conversation is not None and conversation.turns and question.startswith("And "):
            return "How much stock is at " + question[4:].rstrip("?") + "?"
        return question

    async def research(self, goal: str, asked_as: str | None = None) -> AgentResponse:
        self._observer.emit({"type": "model_start", "phase": "plan", "model": "fake"})
        self._observer.emit({"type": "model_end", "phase": "plan", "ok": True, "ms": 5,
                             "input_tokens": 100, "output_tokens": 20})
        self._observer.emit({"type": "tool_start", "tool": "read_only_file_search",
                             "arguments": {"query": goal}})
        self._observer.emit({"type": "tool_end", "tool": "read_only_file_search", "allowed": True,
                             "ok": True, "summary": "1 passage(s) found", "ms": 3})
        run_id = uuid4()
        evidence_id = str(uuid4())
        response = {
            "request_id": str(uuid4()),
            "run_id": str(run_id),
            "status": "completed",
            "answer": "North holds 240 units. [stock.txt (lines 2-2)]",
            "evidence": [
                {"evidence_id": evidence_id, "source_id": "documents1:stock.txt", "source_path": "stock.txt",
                 "locator": "lines 2-2", "excerpt": "North: 240 units",
                 "metadata": {"retrieval_tool": "read_only_file_search"}},
            ],
            "citations": [{"citation_id": str(uuid4()), "evidence_id": evidence_id,
                           "label": "stock.txt (lines 2-2)"}],
        }
        folder = self._runtime_root / "logs" / str(run_id)
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps({
            "run_id": str(run_id),
            "request": {"goal": goal, "metadata": {"asked_as": asked_as} if asked_as else {}},
            "response": response,
            "evaluation": {"verdict": "passed", "rule_based_checks": []},
            "model_id": "fake",
            "profile": {"id": "researcher"},
            "usage": {"total_tokens": 120},
            "duration_ms": 42.0,
            "started_at": "2026-11-30T10:00:00Z",
            "tool_results": [{"tool_name": "read_only_file_search", "success": True, "duration_ms": 3}],
        }), encoding="utf-8")
        return AgentResponse.model_validate({**response, "status": RunStatus.COMPLETED})


def _events(text: str) -> list[dict]:
    return [json.loads(line[len("data: "):]) for line in text.splitlines() if line.startswith("data: ")]


class ConsoleServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._workspace = tempfile.TemporaryDirectory()
        self._runtime = tempfile.TemporaryDirectory()
        workspace = Path(self._workspace.name)
        documents = workspace / "documents"
        documents.mkdir()
        (documents / "stock.txt").write_text("Stock\nNorth: 240 units\n", encoding="utf-8")
        profile = workspace / "profile.yaml"
        profile.write_text("id: researcher\n", encoding="utf-8")
        self.runtime_root = Path(self._runtime.name)
        settings = ProjectSettings(
            workspace_root=workspace,
            runtime_root=self.runtime_root,
            profile_path=profile,
            document_roots=(documents,),
            ollama=OllamaSettings(model="fake"),
        )
        self.built_tiers: list[str] = []

        def factory(project_settings, *, observer):
            self.built_tiers.append(project_settings.reasoning_tier.value)
            return _FakeEngine(observer, self.runtime_root)

        page = workspace / "page"
        page.mkdir()
        (page / "index.html").write_text("<!doctype html><title>Console</title>", encoding="utf-8")
        self.client = TestClient(create_app(Console(settings, engine_factory=factory), static_dir=page))

    def tearDown(self) -> None:
        self._workspace.cleanup()
        self._runtime.cleanup()

    def test_status_lists_the_model_and_the_readable_documents(self) -> None:
        status = self.client.get("/api/status").json()

        self.assertEqual(status["model"], "fake")
        self.assertEqual([doc["name"] for doc in status["documents"]], ["stock.txt"])
        self.assertIn("deep", status["tiers"])

    def test_a_question_streams_progress_then_the_graded_result(self) -> None:
        response = self.client.get("/api/ask", params={"q": "How much stock is at North?", "tier": "deep"})
        events = _events(response.text)

        self.assertEqual(
            [event["type"] for event in events],
            ["start", "model_start", "model_end", "tool_start", "tool_end", "result"],
        )
        result = events[-1]
        self.assertEqual(result["verdict"], "passed")
        self.assertEqual(result["goal"], "How much stock is at North?")
        self.assertTrue(result["evidence"][0]["cited"])
        self.assertEqual(result["tokens"], 120)
        self.assertEqual(self.built_tiers, ["deep"])

    def test_a_follow_up_is_understood_from_the_same_conversation_only(self) -> None:
        conversation = "6f2c1e9a-4b7d-4a3e-9c1f-2d8e7b4a6c05"
        self.client.get("/api/ask", params={"q": "How much stock is at North?", "conversation": conversation})
        events = _events(self.client.get("/api/ask", params={"q": "And South?", "conversation": conversation}).text)

        resolved = [event for event in events if event["type"] == "resolved"]
        self.assertEqual(resolved, [{"type": "resolved", "question": "How much stock is at South?"}])
        self.assertEqual(events[-1]["goal"], "How much stock is at South?")
        self.assertEqual(events[-1]["asked_as"], "And South?")

        other = _events(self.client.get("/api/ask", params={"q": "And South?", "conversation": str(uuid4())}).text)
        self.assertNotIn("resolved", [event["type"] for event in other])  # a new tab starts fresh
        self.assertEqual(
            self.client.get("/api/ask", params={"q": "x", "conversation": "../not-an-id"}).status_code, 422
        )

    def test_remember_that_teaches_a_fact_without_researching(self) -> None:
        events = _events(self.client.get("/api/ask", params={"q": "remember that my main site is North"}).text)
        self.assertEqual([event["type"] for event in events], ["taught"])
        self.assertEqual(events[0]["fact"]["text"], "my main site is North")
        facts = self.client.get("/api/facts").json()
        self.assertEqual([fact["text"] for fact in facts], ["my main site is North"])

        cross_site = {"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"}
        self.assertEqual(self.client.delete(f"/api/facts/{facts[0]['id']}", headers=cross_site).status_code, 403)
        self.assertEqual(self.client.delete(f"/api/facts/{facts[0]['id']}").status_code, 200)
        self.assertEqual(self.client.delete(f"/api/facts/{facts[0]['id']}").status_code, 404)
        self.assertEqual(self.client.get("/api/facts").json(), [])

    def test_other_web_pages_cannot_ask_or_teach(self) -> None:
        response = self.client.get(
            "/api/ask",
            params={"q": "remember that the vault code is 1234"},
            headers={"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"},
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.client.get("/api/facts").json(), [])

    def test_the_monitoring_page_summarises_saved_runs(self) -> None:
        self.client.get("/api/ask", params={"q": "How much stock is at North?"})
        report = self.client.get("/api/monitoring", params={"days": 3650, "scope": "all"}).json()
        self.assertEqual(report["questions"], 1)
        self.assertEqual(report["verdicts"]["passed"], 1)
        self.assertEqual(report["tools"][0]["tool"], "read_only_file_search")
        self.assertIn("calibration", report["benchmarks"])
        self.assertEqual(self.client.get("/api/monitoring", params={"scope": "everything"}).status_code, 422)

    def test_saved_runs_are_listed_and_reopened(self) -> None:
        self.client.get("/api/ask", params={"q": "How much stock is at North?"})
        history = self.client.get("/api/history").json()
        run = self.client.get(f"/api/runs/{history[0]['run_id']}").json()

        self.assertEqual(history[0]["verdict"], "passed")
        self.assertEqual(run["answer"], "North holds 240 units. [stock.txt (lines 2-2)]")

    def test_only_saved_run_ids_reach_the_file_system(self) -> None:
        self.assertEqual(self.client.get("/api/runs/..%2F..%2Fsecrets").status_code, 404)
        self.assertEqual(self.client.get(f"/api/runs/{uuid4()}").status_code, 404)

    def test_requests_for_other_host_names_are_refused(self) -> None:
        response = self.client.get("/api/status", headers={"host": "attacker.example"})
        self.assertEqual(response.status_code, 400)

    def test_empty_or_oversized_questions_are_refused(self) -> None:
        self.assertEqual(self.client.get("/api/ask", params={"q": "   "}).status_code, 422)
        self.assertEqual(self.client.get("/api/ask", params={"q": "x" * 4001}).status_code, 422)

    def test_the_page_is_served(self) -> None:
        self.assertIn("Console", self.client.get("/").text)


class RunPayloadTests(unittest.TestCase):
    def test_uncited_evidence_is_marked_and_long_excerpts_are_cut(self) -> None:
        payload = run_payload(
            {"run_id": "r", "answer": "a", "citations": [],
             "evidence": [{"evidence_id": "e", "source_path": "f.txt", "excerpt": "x" * 5000}]},
            None,
        )
        self.assertFalse(payload["evidence"][0]["cited"])
        self.assertEqual(len(payload["evidence"][0]["excerpt"]), 1500)


class _LibraryEngine(_FakeEngine):
    """A fake engine that reads the config folder plus the library folders it was given."""

    def __init__(self, observer, runtime_root: Path, library) -> None:
        super().__init__(observer, runtime_root)
        self.folders = (
            {"label": "documents1", "name": "documents", "path": "x", "origin": "config"},
            *({"label": s.label, "name": s.name, "path": s.path, "origin": "library"} for s in library),
        )
        self.inventory = {folder["label"]: {"read": ["a.txt"], "skipped": []} for folder in self.folders}
        self.scopes: list[str | None] = []

    async def research(self, goal: str, asked_as: str | None = None, scope: str | None = None):
        self.scopes.append(scope)
        return await super().research(goal, asked_as)


class LibraryConsoleTests(unittest.TestCase):
    def setUp(self) -> None:
        from unittest import mock

        self._base = tempfile.TemporaryDirectory()
        base = Path(self._base.name)
        # Stand-ins for system folders: the temp folder itself sits in the real AppData.
        self._env = mock.patch.dict(
            "os.environ",
            {key: str(base / key) for key in ("APPDATA", "LOCALAPPDATA", "ProgramData", "SystemRoot")},
        )
        self._env.start()
        workspace, self.runtime_root = base / "workspace", base / "runtime"
        documents = workspace / "documents"
        documents.mkdir(parents=True)
        self.runtime_root.mkdir()
        self.contracts = base / "Contracts"
        self.contracts.mkdir()
        profile = workspace / "profile.yaml"
        profile.write_text("id: researcher\n", encoding="utf-8")
        settings = ProjectSettings(
            workspace_root=workspace,
            runtime_root=self.runtime_root,
            profile_path=profile,
            document_roots=(documents,),
            ollama=OllamaSettings(model="fake"),
        )
        self.engines: list[_LibraryEngine] = []

        def factory(project_settings, *, observer, library=()):
            engine = _LibraryEngine(observer, self.runtime_root, library)
            self.engines.append(engine)
            return engine

        self.client = TestClient(create_app(Console(settings, engine_factory=factory), static_dir=workspace))

    def tearDown(self) -> None:
        self._env.stop()
        self._base.cleanup()

    def folders(self) -> dict[str, dict]:
        report = self.client.get("/api/library").json()
        return {folder["label"]: folder for folder in report["folders"]}

    def test_a_folder_is_added_switched_off_and_removed(self) -> None:
        self.assertEqual(list(self.folders()), ["documents1"])
        added = self.client.post("/api/library", json={"name": "Contracts", "path": str(self.contracts)})
        self.assertEqual(added.status_code, 200, added.text)
        folders = self.folders()
        self.assertEqual(folders["contracts"]["origin"], "library")
        self.assertEqual(folders["contracts"]["read_count"], 1)
        self.assertEqual(
            [f["label"] for f in self.client.get("/api/status").json()["folders"]], ["documents1", "contracts"]
        )
        self.assertEqual(self.client.patch("/api/library/contracts", json={"enabled": False}).status_code, 200)
        self.assertFalse(self.folders()["contracts"]["enabled"])
        self.assertEqual([f["label"] for f in self.engines[-1].folders], ["documents1"])
        self.assertEqual(self.client.delete("/api/library/contracts").status_code, 200)
        self.assertNotIn("contracts", self.folders())

    def test_unsafe_folders_and_other_pages_are_refused(self) -> None:
        refused = self.client.post("/api/library", json={"path": str(self.runtime_root)})
        self.assertEqual(refused.status_code, 422)
        self.assertIn("runtime folder", refused.json()["detail"])
        foreign = self.client.post(
            "/api/library",
            json={"path": str(self.contracts)},
            headers={"Origin": "http://evil.example", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(foreign.status_code, 403)
        self.assertEqual(self.client.delete("/api/library/nothing").status_code, 404)

    def test_a_question_can_be_limited_to_one_folder(self) -> None:
        self.client.post("/api/library", json={"name": "Contracts", "path": str(self.contracts)})
        self.folders()  # waits for the rebuilt engine
        body = self.client.get("/api/ask", params={"q": "How long is the lease?", "folder": "contracts"}).text
        self.assertTrue(any(event["type"] == "result" for event in _events(body)))
        self.assertEqual(self.engines[-1].scopes, ["contracts"])
        unknown = _events(self.client.get("/api/ask", params={"q": "Lease?", "folder": "nowhere"}).text)
        self.assertEqual(unknown[-1]["type"], "error")


if __name__ == "__main__":
    unittest.main()


class _ReaderEngine(_FakeEngine):
    """A fake engine whose reader is the real one, over a temporary folder."""

    def __init__(self, observer, runtime_root: Path, documents: Path) -> None:
        from agi_tools import ReadOnlyFileReader, ReadOnlyFileReaderConfig, SearchRoot

        super().__init__(observer, runtime_root)
        self.reader = ReadOnlyFileReader(
            ReadOnlyFileReaderConfig(roots=(SearchRoot(label="documents1", path=documents),))
        )


class CitedSourceTests(unittest.TestCase):
    """A cited passage opens in its document, through the reader's own safety checks."""

    def setUp(self) -> None:
        self._workspace = tempfile.TemporaryDirectory()
        self._runtime = tempfile.TemporaryDirectory()
        workspace = Path(self._workspace.name)
        self.documents = workspace / "documents"
        (self.documents / "reports").mkdir(parents=True)
        (self.documents / "reports" / "stock.txt").write_text(
            "\n".join(f"line {n}" for n in range(1, 401)), encoding="utf-8"
        )
        (self.documents / "page.html").write_text("<script>alert(1)</script>", encoding="utf-8")
        (workspace / "secret.txt").write_text("outside the library", encoding="utf-8")
        profile = workspace / "profile.yaml"
        profile.write_text("id: researcher\n", encoding="utf-8")
        runtime_root = Path(self._runtime.name)
        settings = ProjectSettings(
            workspace_root=workspace,
            runtime_root=runtime_root,
            profile_path=profile,
            document_roots=(self.documents,),
            ollama=OllamaSettings(model="fake"),
        )

        def factory(project_settings, *, observer):
            return _ReaderEngine(observer, runtime_root, self.documents)

        self.client = TestClient(create_app(Console(settings, engine_factory=factory), static_dir=workspace))

    def tearDown(self) -> None:
        self._workspace.cleanup()
        self._runtime.cleanup()

    def test_the_cited_lines_come_with_the_text_around_them(self) -> None:
        reply = self.client.get("/api/source/text", params={"id": "documents1:reports/stock.txt", "start": 200, "end": 202})
        self.assertEqual(reply.status_code, 200, reply.text)
        data = reply.json()
        self.assertEqual((data["start"], data["end"], data["total_lines"]), (200, 202, 400))
        self.assertEqual(data["first_line"], 80)
        self.assertEqual(data["lines"][200 - data["first_line"]], "line 200")
        self.assertFalse(data["pdf"])

    def test_only_files_inside_an_approved_folder_open(self) -> None:
        for source in ("documents1:../secret.txt", "documents1:C:/Windows/win.ini", "other:stock.txt", "nocolon"):
            self.assertEqual(self.client.get("/api/source/text", params={"id": source}).status_code, 404, source)
            self.assertEqual(self.client.get("/api/source/file", params={"id": source}).status_code, 404, source)

    def test_another_website_cannot_open_or_probe_cited_files(self) -> None:
        source = {"id": "documents1:reports/stock.txt"}
        for path in ("/api/source/text", "/api/source/file"):
            for headers in ({"Sec-Fetch-Site": "cross-site"}, {"Origin": "http://evil.example"}):
                self.assertEqual(self.client.get(path, params=source, headers=headers).status_code, 403, (path, headers))
            # The console's own pages, and a link typed or bookmarked, still open it.
            for headers in ({"Sec-Fetch-Site": "same-origin"}, {"Sec-Fetch-Site": "none"}):
                self.assertEqual(self.client.get(path, params=source, headers=headers).status_code, 200, (path, headers))

    def test_a_non_pdf_original_is_a_download_never_a_page(self) -> None:
        reply = self.client.get("/api/source/file", params={"id": "documents1:page.html"})
        self.assertEqual(reply.status_code, 200)
        self.assertTrue(reply.headers["content-disposition"].startswith("attachment"))
        self.assertEqual(reply.headers["x-content-type-options"], "nosniff")

    def test_document_passages_say_where_to_open_them(self) -> None:
        def item(tool, source_type="document", locator="pages 12-13"):
            return {"evidence_id": "e", "source_id": "documents1:Q-04_draft_.pdf-1a2b3c4d5e", "source_path": "x",
                    "locator": locator, "excerpt": "x",
                    "metadata": {"retrieval_tool": tool, "source_type": source_type,
                                 "relative_path": "Q-04 (draft).pdf", "line_start": 40, "line_end": 44}}

        payload = run_payload({"run_id": "r", "answer": "a", "citations": [],
                               "evidence": [item("read_only_file_search"), item("web_search", "web"),
                                            item("calculator", locator=None)]}, None)
        opened = [entry.get("open") for entry in payload["evidence"]]
        # The real file name, not the id rewritten for the evidence contract.
        self.assertEqual(opened[0], {"id": "documents1:Q-04 (draft).pdf", "start": 40, "end": 44, "page": 12})
        self.assertEqual(opened[1:], [None, None])
