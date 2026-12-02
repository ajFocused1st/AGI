"""The document library: which folders may be added, and how the list is kept."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agi_knowledge import Library, SourceError, check_folder, label_for


class FolderRuleTests(unittest.TestCase):
    def setUp(self) -> None:
        self._base = tempfile.TemporaryDirectory()
        self.base = Path(self._base.name).resolve()
        self.workspace = self.base / "AGI"
        self.runtime = self.base / "AGI_Runtime"
        self.docs = self.base / "Documents" / "Contracts"
        for folder in (self.workspace / "12_Documents" / "real_v1", self.workspace / "01_Core", self.runtime, self.docs):
            folder.mkdir(parents=True)
        self.system = self.base / "Windows"
        self.system.mkdir()
        # Stand-ins for the real system folders: the test's own temp folder sits inside the
        # real AppData, which the rules (rightly) refuse.
        stand_ins = {
            name: str(self.base / folder)
            for name, folder in (
                ("APPDATA", "AppData/Roaming"), ("LOCALAPPDATA", "AppData/Local"),
                ("ProgramFiles", "Program Files"), ("ProgramFiles(x86)", "Program Files (x86)"),
                ("ProgramData", "ProgramData"),
            )
        }
        self._env = mock.patch.dict(os.environ, {"SystemRoot": str(self.system), **stand_ins})
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()
        self._base.cleanup()

    def check(self, path: Path | str, existing=(), other_roots=()):
        return check_folder(
            path, existing=existing, other_roots=other_roots, runtime_root=self.runtime, workspace_root=self.workspace
        )

    def test_an_ordinary_document_folder_is_accepted(self) -> None:
        self.assertEqual(self.check(self.docs), self.docs)
        # The workspace's own document folder is allowed too.
        documents = self.workspace / "12_Documents" / "real_v1"
        self.assertEqual(self.check(documents), documents)

    def test_unsafe_or_unusable_folders_are_refused_with_a_reason(self) -> None:
        file = self.docs / "note.txt"
        file.write_text("x", encoding="utf-8")
        cases = {
            "": "enter a folder path",
            "relative\\folder": "full path",
            str(self.base / "missing"): "no folder exists",
            str(file): "is a file",
            Path(self.base.anchor): "whole drive",
            str(self.system / "System32") if (self.system / "System32").mkdir() is None else "": "Windows system folder",
            str(self.runtime): "runtime folder",
            str(self.workspace / "01_Core"): "source code",
            str(self.workspace): "engine's own workspace",
            str(self.base): "engine's own workspace",
            r"\\server\share": "network",
        }
        for path, reason in cases.items():
            with self.assertRaises(SourceError, msg=str(path)) as caught:
                self.check(path)
            self.assertIn(reason, str(caught.exception), str(path))

    def test_overlapping_folders_are_refused(self) -> None:
        inner = self.docs / "2026"
        inner.mkdir()
        with self.assertRaisesRegex(SourceError, "overlaps"):
            self.check(inner, other_roots=[self.docs])
        with self.assertRaisesRegex(SourceError, "overlaps"):
            self.check(self.docs.parent, other_roots=[self.docs])

    def test_labels_are_short_safe_and_unique(self) -> None:
        self.assertEqual(label_for("Ferry Docs 2026", []), "ferry-docs-2026")
        self.assertEqual(label_for("Ferry Docs 2026", ["ferry-docs-2026"]), "ferry-docs-2026-2")
        self.assertEqual(label_for("documents1", []), "lib-documents1")  # never a config label
        self.assertEqual(label_for("!!!", []), "folder")


class LibraryTests(FolderRuleTests):
    def library(self) -> Library:
        return Library(self.runtime / "library" / "sources.json", runtime_root=self.runtime, workspace_root=self.workspace)

    def test_added_folders_are_kept_switched_and_removed(self) -> None:
        library = self.library()
        source = library.add("Contracts", self.docs)
        self.assertEqual(source.label, "contracts")
        self.assertTrue(source.enabled)
        # A new Library object reads the same saved list.
        self.assertEqual([item.label for item in self.library().enabled()], ["contracts"])
        library.set_enabled("contracts", False)
        self.assertEqual(self.library().enabled(), [])
        self.assertEqual(len(self.library().sources()), 1)
        library.remove("contracts")
        self.assertEqual(self.library().sources(), [])

    def test_a_folder_already_in_the_library_or_config_is_not_added_twice(self) -> None:
        library = self.library()
        library.add("Contracts", self.docs)
        with self.assertRaisesRegex(SourceError, "overlaps"):
            library.add("Again", self.docs)
        documents = self.workspace / "12_Documents" / "real_v1"
        with self.assertRaisesRegex(SourceError, "overlaps"):
            library.add("Config folder", documents, other_roots=[documents])

    def test_unknown_labels_and_a_damaged_file_are_handled(self) -> None:
        library = self.library()
        with self.assertRaises(SourceError):
            library.remove("nothing")
        library.path.parent.mkdir(parents=True, exist_ok=True)
        library.path.write_text("{not json", encoding="utf-8")
        self.assertEqual(library.sources(), [])


if __name__ == "__main__":
    unittest.main()
