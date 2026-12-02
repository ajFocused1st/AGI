from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from agi_agent_runtime import ReasoningTier

from operator_research_engine.settings import ProjectSettings, load_settings, read_env_file


class ProjectSettingsTests(unittest.TestCase):
    def test_default_configuration_preserves_runtime_separation(self) -> None:
        settings = load_settings()
        self.assertEqual(settings.workspace_root, Path(r"C:\AGI"))
        self.assertEqual(settings.runtime_root, Path(r"C:\AGI_Runtime"))
        self.assertEqual(settings.reasoning_tier, ReasoningTier.STANDARD)

    def test_reasoning_tier_environment_override_is_validated(self) -> None:
        with patch.dict("os.environ", {"AGI_REASONING_TIER": "deep"}, clear=False):
            settings = load_settings()

        self.assertEqual(settings.reasoning_tier, ReasoningTier.DEEP)

    def test_runtime_inside_workspace_is_rejected(self) -> None:
        base = load_settings().model_dump()
        base["runtime_root"] = Path(r"C:\AGI\runtime")
        with self.assertRaises(ValueError):
            ProjectSettings.model_validate(base)

    def test_invalid_reasoning_tier_is_rejected(self) -> None:
        base = load_settings().model_dump()
        base["reasoning_tier"] = "expensive"
        with self.assertRaises(ValueError):
            ProjectSettings.model_validate(base)

    def test_env_file_values_are_read_without_quotes_or_comments(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text(
                '# a comment\nBRAVE_SEARCH_API_KEY="abc123"\nEMPTY=\nexport OTHER=x y\nnot a pair\n',
                encoding="utf-8",
            )
            self.assertEqual(read_env_file(path), {"BRAVE_SEARCH_API_KEY": "abc123", "OTHER": "x y"})
            self.assertEqual(read_env_file(Path(folder) / "missing.env"), {})

    def test_web_key_comes_from_the_environment_and_stays_secret(self) -> None:
        with patch.dict("os.environ", {"BRAVE_SEARCH_API_KEY": "secret-test-key"}, clear=False):
            settings = load_settings()

        self.assertFalse(settings.web.enabled)  # the default config leaves the web off
        assert settings.web.api_key is not None
        self.assertEqual(settings.web.api_key.get_secret_value(), "secret-test-key")
        self.assertNotIn("secret-test-key", repr(settings))


if __name__ == "__main__":
    unittest.main()
