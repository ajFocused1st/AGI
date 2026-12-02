"""Read-only web search through the Brave Search API, with a daily spending cap."""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from agi_contracts import RiskLevel
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agi_tool_core.base import BaseTool, ToolInputError


BRAVE_WEB_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
MAX_QUERY_LENGTH = 200
MAX_RESULTS = 10
_MAX_TEXT = 600
_MAX_EXTRA_SNIPPETS = 3
_TAG = re.compile(r"<[^>]+>")

# (url, headers, timeout) -> parsed JSON body. Replaced in tests; never logs the key.
Transport = Callable[[str, dict[str, str], float], dict[str, object]]


class WebSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=MAX_QUERY_LENGTH)

    @field_validator("query")
    @classmethod
    def query_must_be_single_line(cls, value: str) -> str:
        return " ".join(value.replace("\x00", " ").split())


class WebResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    domain: str
    snippet: str
    age: str | None = None
    content_sha256: str


class WebSearchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    results: list[WebResult]
    searches_left_today: int


@dataclass(frozen=True)
class WebSearchConfig:
    api_key: str = field(repr=False)
    results_per_search: int = 5
    max_searches_per_day: int = 100
    timeout_seconds: float = 10.0
    # Where today's search count is kept, so the daily cap survives restarts.
    usage_path: Path | None = None


class DailySearchCounter:
    """Counts searches per calendar day in a small JSON file (or in memory without one)."""

    def __init__(self, limit: int, path: Path | None, today: Callable[[], date] = date.today) -> None:
        self._limit = limit
        self._path = path
        self._today = today
        self._lock = threading.Lock()
        self._memory: dict[str, int] = {}

    def take(self) -> int:
        """Use one search from today's allowance; return how many are left after it."""

        with self._lock:
            day = self._today().isoformat()
            used = self._read().get(day, 0)
            if used >= self._limit:
                raise ToolInputError(
                    f"the daily web search limit ({self._limit}) is reached; try again tomorrow"
                )
            self._write({day: used + 1})
            return self._limit - used - 1

    def _read(self) -> dict[str, int]:
        if self._path is None:
            return dict(self._memory)
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {str(key): int(value) for key, value in raw.items() if isinstance(value, int)}

    def _write(self, counts: dict[str, int]) -> None:
        if self._path is None:
            self._memory = counts
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps(counts), encoding="utf-8")
        temporary.replace(self._path)


def _urllib_transport(url: str, headers: dict[str, str], timeout: float) -> dict[str, object]:
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https host
            body = response.read(2_000_000)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise ToolInputError("the web search key was refused; check BRAVE_SEARCH_API_KEY") from exc
        if exc.code == 429:
            raise ToolInputError("the web search service is rate limited or out of credit") from exc
        raise ToolInputError(f"the web search service returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ToolInputError("the web search service could not be reached") from exc
    parsed = json.loads(body.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ToolInputError("the web search service returned an unexpected reply")
    return parsed


def _clean(value: object, limit: int = _MAX_TEXT) -> str:
    if not isinstance(value, str):
        return ""
    text = html.unescape(_TAG.sub("", value))
    return " ".join(text.replace("\x00", " ").split())[:limit]


class WebSearch(BaseTool[WebSearchInput, WebSearchOutput]):
    """Search the public web; results are untrusted text with their page addresses."""

    name = "web_search"
    description = (
        "Search the public web for facts the local documents do not contain. Returns page "
        "titles, addresses and text snippets. Use a short, specific query."
    )
    # The query leaves this computer for an outside service; nothing is changed anywhere.
    risk_level = RiskLevel.MEDIUM
    permissions_required = ("network.web_search",)
    human_approval_required = False
    timeout_seconds = 20.0
    input_model = WebSearchInput
    output_model = WebSearchOutput

    def __init__(
        self,
        config: WebSearchConfig,
        *,
        transport: Transport | None = None,
        counter: DailySearchCounter | None = None,
    ) -> None:
        if not config.api_key.strip():
            raise ValueError("a web search API key is required")
        self._config = config
        self._transport = transport or _urllib_transport
        self._counter = counter or DailySearchCounter(config.max_searches_per_day, config.usage_path)

    async def run(self, tool_input: WebSearchInput) -> WebSearchOutput:
        left = self._counter.take()
        parameters = urllib.parse.urlencode(
            {
                "q": tool_input.query,
                "count": max(1, min(MAX_RESULTS, self._config.results_per_search)),
                "extra_snippets": "true",
                "safesearch": "moderate",
                "text_decorations": "false",
            }
        )
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self._config.api_key,
            "User-Agent": "agi-research-engine/0.1",
        }
        body = await asyncio.to_thread(
            self._transport,
            f"{BRAVE_WEB_SEARCH_URL}?{parameters}",
            headers,
            min(self._config.timeout_seconds, self.timeout_seconds - 1),
        )
        return WebSearchOutput(
            query=tool_input.query,
            results=self._results(body),
            searches_left_today=left,
        )

    def _results(self, body: dict[str, object]) -> list[WebResult]:
        web = body.get("web")
        raw_results = web.get("results") if isinstance(web, dict) else None
        if not isinstance(raw_results, list):
            return []
        results: list[WebResult] = []
        for raw in raw_results[:MAX_RESULTS]:
            if not isinstance(raw, dict):
                continue
            url = raw.get("url")
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                continue
            domain = (urllib.parse.urlsplit(url).hostname or "").removeprefix("www.")
            extras = raw.get("extra_snippets")
            parts = [_clean(raw.get("description"))]
            if isinstance(extras, list):
                parts.extend(_clean(item) for item in extras[:_MAX_EXTRA_SNIPPETS])
            snippet = " ".join(part for part in dict.fromkeys(parts) if part)
            title = _clean(raw.get("title"), 200)
            if not snippet or not domain:
                continue
            age = _clean(raw.get("age"), 40) or None
            digest = hashlib.sha256(f"{url}\n{title}\n{snippet}".encode("utf-8")).hexdigest()
            results.append(
                WebResult(
                    title=title or domain,
                    url=url[:2000],
                    domain=domain[:200],
                    snippet=snippet,
                    age=age,
                    content_sha256=digest,
                )
            )
        return results
