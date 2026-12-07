from __future__ import annotations

import unittest
from unittest.mock import patch

from agi_agent_runtime import ReasoningTier
from agi_tools import ReadOnlyFileSearch
from operator_research_engine.dependencies import SharedCaches, build_engine
from operator_research_engine.settings import RetrievalSettings, load_settings


class DependencyCompositionTests(unittest.TestCase):
    def test_runtime_critique_follows_reasoning_policy(self) -> None:
        with patch.dict("os.environ", {"OLLAMA_MODEL": "qwen3:8b"}, clear=False):
            base = load_settings().model_copy(update={"reasoning_tier": ReasoningTier.STANDARD})
            deep = load_settings().model_copy(update={"reasoning_tier": ReasoningTier.DEEP})

        with patch("operator_research_engine.dependencies.OllamaAdapter", return_value=object()):
            standard_engine = build_engine(base)
            deep_engine = build_engine(deep)

        self.assertFalse(standard_engine._runtime._enable_model_critique)
        self.assertTrue(deep_engine._runtime._enable_model_critique)
        self.assertIn("read_only_file_reader", standard_engine._runtime._tools.tools)

    def test_engines_built_together_share_one_extractor_and_embedder(self) -> None:
        # The console builds one engine per tier; their caches must be loaded once, not four times.
        with patch.dict("os.environ", {"OLLAMA_MODEL": "qwen3:8b"}, clear=False):
            base = load_settings().model_copy(
                update={
                    "reasoning_tier": ReasoningTier.STANDARD,
                    "retrieval": RetrievalSettings(embedding_model="nomic-embed-text"),
                }
            )
        deep = base.model_copy(update={"reasoning_tier": ReasoningTier.DEEP})
        shared = SharedCaches()
        with (
            patch("operator_research_engine.dependencies.OllamaAdapter", return_value=object()),
            patch.object(ReadOnlyFileSearch, "warm_up", return_value=None),
        ):
            first = build_engine(base, shared=shared)
            second = build_engine(deep, shared=shared)
            alone = build_engine(base)

        self.assertIs(first.reader.extractor, second.reader.extractor)
        self.assertIsNot(first.reader.extractor, alone.reader.extractor)
        self.assertIsNotNone(shared.embedder(base))
        self.assertIs(shared.embedder(base), shared.embedder(deep))
        other_root = base.model_copy(update={"runtime_root": base.runtime_root / "elsewhere"})
        self.assertIsNot(shared.embedder(base), shared.embedder(other_root))


if __name__ == "__main__":
    unittest.main()
