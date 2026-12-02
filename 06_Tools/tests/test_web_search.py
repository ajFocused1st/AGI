from __future__ import annotations

import tempfile
import unittest
import urllib.parse
from datetime import date
from pathlib import Path

from agi_contracts import ToolRequest
from agi_tools import DailySearchCounter, ToolRegistry, WebSearch, WebSearchConfig


def _reply() -> dict[str, object]:
    return {
        "web": {
            "results": [
                {
                    "title": "Harbor <strong>Lighthouse</strong> history",
                    "url": "https://www.example.org/lighthouse",
                    "description": "The lighthouse was first lit in <strong>1871</strong> &amp; rebuilt later.",
                    "extra_snippets": ["Its lamp is 22 metres above the sea."],
                    "age": "March 3, 2024",
                },
                {"title": "No address", "description": "dropped"},
                {"title": "Not a web page", "url": "file:///etc/passwd", "description": "dropped"},
                {"title": "Empty", "url": "https://empty.example.com", "description": ""},
            ]
        }
    }


class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    def tool(self, *, limit: int = 5, path: Path | None = None) -> tuple[WebSearch, list]:
        calls: list = []

        def transport(url: str, headers: dict[str, str], timeout: float) -> dict[str, object]:
            calls.append((url, headers, timeout))
            return _reply()

        config = WebSearchConfig(api_key="test-key", max_searches_per_day=limit, usage_path=path)
        return WebSearch(config, transport=transport), calls

    async def search(self, tool: WebSearch, query: str = "harbor lighthouse first lit"):
        registry = ToolRegistry()
        registry.register(tool)
        return await registry.execute(
            ToolRequest(tool_name="web_search", arguments={"query": query}),
            granted_permissions={"network.web_search"},
        )

    async def test_results_are_cleaned_text_with_their_page_address(self) -> None:
        tool, calls = self.tool()
        decision, result = await self.search(tool)

        self.assertTrue(decision.allowed)
        self.assertTrue(result.success, result.error)
        results = result.output["results"]
        self.assertEqual(len(results), 1)
        first = results[0]
        self.assertEqual(first["title"], "Harbor Lighthouse history")
        self.assertEqual(first["domain"], "example.org")
        self.assertEqual(
            first["snippet"],
            "The lighthouse was first lit in 1871 & rebuilt later. Its lamp is 22 metres above the sea.",
        )
        self.assertEqual(len(first["content_sha256"]), 64)
        url, headers, _ = calls[0]
        self.assertEqual(urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["q"], ["harbor lighthouse first lit"])
        self.assertEqual(headers["X-Subscription-Token"], "test-key")

    async def test_the_key_is_never_shown_in_the_config(self) -> None:
        self.assertNotIn("test-key", repr(WebSearchConfig(api_key="test-key")))

    async def test_needs_its_permission(self) -> None:
        tool, calls = self.tool()
        registry = ToolRegistry()
        registry.register(tool)
        decision, result = await registry.execute(
            ToolRequest(tool_name="web_search", arguments={"query": "x"}),
            granted_permissions=set(),
        )
        self.assertFalse(decision.allowed)
        self.assertFalse(result.success)
        self.assertEqual(calls, [])

    async def test_stops_at_the_daily_limit_and_remembers_it(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "usage.json"
            tool, calls = self.tool(limit=2, path=path)
            first = (await self.search(tool))[1]
            second = (await self.search(tool))[1]
            self.assertEqual(first.output["searches_left_today"], 1)
            self.assertEqual(second.output["searches_left_today"], 0)

            restarted, restarted_calls = self.tool(limit=2, path=path)
            _, third = await self.search(restarted)
            self.assertFalse(third.success)
            self.assertIn("daily web search limit", third.error)
            self.assertEqual(restarted_calls, [])  # no request is sent past the limit
            self.assertEqual(len(calls), 2)

    def test_a_new_day_starts_a_new_allowance(self) -> None:
        today = [date(2026, 1, 1)]
        counter = DailySearchCounter(1, None, today=lambda: today[0])
        self.assertEqual(counter.take(), 0)
        today[0] = date(2026, 1, 2)
        self.assertEqual(counter.take(), 0)

    def test_an_empty_key_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            WebSearch(WebSearchConfig(api_key="  "))


if __name__ == "__main__":
    unittest.main()
