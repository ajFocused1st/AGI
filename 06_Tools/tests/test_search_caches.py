"""The caches that keep searching a large folder fast must never change what a search finds."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agi_tools import DocumentTextExtractor, OllamaPassageEmbedder, ReadOnlyFileSearch, ReadOnlyFileSearchConfig, SearchRoot
from agi_tools import document_text, file_search
from agi_tools.file_search import ReadOnlyFileSearchInput


class PassageCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary.name)
        self.file = self.root / "depot.md"
        self.file.write_text("# Depot\n\nThe depot shipped 400 crates in March.\n", encoding="utf-8")
        self.tool = ReadOnlyFileSearch(ReadOnlyFileSearchConfig(roots=(SearchRoot(label="docs", path=self.root),)))

    def tearDown(self) -> None:
        self._temporary.cleanup()

    async def search(self, query: str) -> str:
        output = await self.tool.run(ReadOnlyFileSearchInput(query=query))
        return " ".join(match.snippet for match in output.matches)

    async def test_an_edited_document_is_split_again(self) -> None:
        self.assertIn("400 crates", await self.search("crates shipped"))
        self.file.write_text("# Depot\n\nThe depot shipped 975 crates in March.\n", encoding="utf-8")
        found = await self.search("crates shipped")
        self.assertIn("975 crates", found)
        self.assertNotIn("400 crates", found)

    def test_each_search_gets_its_own_passages_to_score(self) -> None:
        documents, *_ = self.tool._scan(math.inf)
        first = file_search._units(documents, 600)
        for unit in first:
            unit.score, unit.coverage = 99.0, 9
        second = file_search._units(documents, 600)
        self.assertTrue(all(unit.score == 0.0 and unit.coverage == 0 for unit in second))
        self.assertEqual([u.text for u in first], [u.text for u in second])


class ExtractedTextMemoryTests(unittest.TestCase):
    def test_memory_is_bounded_by_characters_and_keeps_the_newest(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            extractor = DocumentTextExtractor()
            paths = []
            for n in range(3):
                path = Path(folder) / f"page{n}.html"
                raw = f"<p>{'word ' * 40} number {n}</p>".encode()
                path.write_bytes(raw)
                paths.append((path, raw))
            with patch.object(document_text, "_MEMORY_CHARS", 450):
                for path, raw in paths:
                    extractor.extract(path, raw, size=len(raw), mtime_ns=1)
            self.assertIsNone(extractor.remembered(paths[0][0], len(paths[0][1]), 1))
            self.assertIsNotNone(extractor.remembered(paths[2][0], len(paths[2][1]), 1))
            self.assertLessEqual(extractor._memory_chars, 450)
            self.assertEqual(extractor._memory_chars, sum(len(v[0]) for v in extractor._memory.values()))


class CachedNormTests(unittest.TestCase):
    def test_similarities_equal_plain_cosine(self) -> None:
        vectors = {"search_query: q": [1.0, 2.0, 2.0], "search_document: a": [2.0, 0.0, 1.0],
                   "search_document: b": [0.0, 3.0, 4.0]}
        with tempfile.TemporaryDirectory() as folder:
            embedder = OllamaPassageEmbedder(
                base_url="http://unused", model="nomic-embed-text", cache_path=Path(folder) / "vectors.json"
            )
            with patch.object(embedder, "_embed", side_effect=lambda inputs: [vectors[i] for i in inputs]):
                for _ in range(2):  # the second call uses the cached lengths
                    scores = embedder.similarities("q", ["a", "b"])
        def cosine(a: list[float], b: list[float]) -> float:
            return sum(x * y for x, y in zip(a, b)) / (math.dist(a, [0] * 3) * math.dist(b, [0] * 3))
        expected = [cosine(vectors["search_query: q"], vectors[f"search_document: {t}"]) for t in "ab"]
        for got, want in zip(scores, expected):
            self.assertAlmostEqual(got, want, places=9)


if __name__ == "__main__":
    unittest.main()
