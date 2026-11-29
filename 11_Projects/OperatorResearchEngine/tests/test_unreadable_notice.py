from __future__ import annotations

import unittest

from agi_tools import SkippedFile
from operator_research_engine.runtime import OperatorResearchEngine


class UnreadableFilesNoticeTests(unittest.TestCase):
    def test_notice_names_each_unreadable_file_and_why(self) -> None:
        engine = OperatorResearchEngine(
            runtime=None,  # type: ignore[arg-type]
            profile=None,  # type: ignore[arg-type]
            unreadable_files=(
                SkippedFile(root_label="documents1", relative_path="q3/report.pdf", reason="unsupported_type"),
                SkippedFile(root_label="documents1", relative_path="dump.txt", reason="not_text"),
            ),
        )

        self.assertEqual(
            engine.unreadable_files_notice(),
            "Note: 2 file(s) in the document folders cannot be searched:\n"
            "  - q3/report.pdf (this file type cannot be searched yet)\n"
            "  - dump.txt (not readable as text)",
        )

    def test_no_notice_when_every_file_is_read(self) -> None:
        engine = OperatorResearchEngine(runtime=None, profile=None)  # type: ignore[arg-type]
        self.assertIsNone(engine.unreadable_files_notice())


if __name__ == "__main__":
    unittest.main()
