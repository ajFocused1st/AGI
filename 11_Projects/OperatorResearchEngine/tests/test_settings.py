from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from agi_agent_runtime import ReasoningTier

from operator_research_engine.settings import (
    ProjectSettings,
    _is_within,
    load_profile,
    load_settings,
    read_env_file,
)

WORKSPACE = Path(__file__).resolve().parents[3]


class ProjectSettingsTests(unittest.TestCase):
    def test_default_configuration_preserves_runtime_separation(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop("AGI_RUNTIME_ROOT", None)
            settings = load_settings()
        self.assertEqual(settings.workspace_root, WORKSPACE)
        # Beside the workspace wherever it was cloned: C:\AGI -> C:\AGI_Runtime.
        self.assertEqual(settings.runtime_root, WORKSPACE.parent / f"{WORKSPACE.name}_Runtime")
        self.assertEqual(settings.reasoning_tier, ReasoningTier.STANDARD)

    def test_config_paths_are_relative_to_the_workspace_not_the_current_folder(self) -> None:
        with tempfile.TemporaryDirectory() as elsewhere:
            previous = os.getcwd()
            os.chdir(elsewhere)
            try:
                settings = load_settings()
                profile = load_profile(settings.profile_path, settings.workspace_root)
            finally:
                os.chdir(previous)
        self.assertEqual(settings.profile_path, WORKSPACE / "02_Agents" / "Profiles" / "researcher.yaml")
        self.assertTrue(all(_is_within(root, WORKSPACE) for root in settings.document_roots))
        self.assertEqual([Path(root) for root in profile.allowed_document_roots], list(settings.document_roots))

    def test_tracked_configs_and_profiles_name_no_machine_specific_path(self) -> None:
        tracked = [
            *(WORKSPACE / "11_Projects" / "OperatorResearchEngine" / "configs").glob("*.yaml"),
            *(WORKSPACE / "02_Agents" / "Profiles").glob("*.yaml"),
        ]
        self.assertTrue(tracked)
        for path in tracked:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.lstrip().startswith("#"):
                    continue
                with self.subTest(path=path.name, line=line):
                    # A drive letter ("C:\", "D:/"), not a URL scheme ("http://").
                    self.assertNotRegex(line, r"(?<![A-Za-z])[A-Za-z]:[\\/]")

    def test_reasoning_tier_environment_override_is_validated(self) -> None:
        with patch.dict("os.environ", {"AGI_REASONING_TIER": "deep"}, clear=False):
            settings = load_settings()

        self.assertEqual(settings.reasoning_tier, ReasoningTier.DEEP)

    def test_runtime_inside_workspace_is_rejected(self) -> None:
        base = load_settings().model_dump()
        base["runtime_root"] = WORKSPACE / "runtime"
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
