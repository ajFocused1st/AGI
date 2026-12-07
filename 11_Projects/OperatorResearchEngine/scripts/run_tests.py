"""Run every offline test folder: the gate behind Test.ps1 and the GitHub Actions workflow.

One list, so the local gate and CI can never disagree about what is tested. A folder that
is missing fails the run rather than quietly dropping its tests. No model is needed.

    python scripts/run_tests.py            # with the interpreter that has the packages
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]

# Paths are exactly as Git stores them: Linux tells "tests" from "Tests".
TEST_ROOTS = (
    "01_Core/Contracts/tests",
    "01_Core/Evaluation/tests",
    "06_Tools/tests",
    "07_Models/Adapters/Ollama/tests",
    "07_Models/Adapters/RunPod/tests",
    "02_Agents/Runtime/tests",
    "03_Cognition/tests",
    "04_Memory/tests",
    "05_Knowledge/tests",
    "15_Monitoring/tests",
    "10_Benchmarks/Runners/QwenBaseline/tests",
    "11_Projects/OperatorResearchEngine/tests",
)


def main() -> int:
    missing = [root for root in TEST_ROOTS if not (WORKSPACE_ROOT / root).is_dir()]
    if missing:
        print("Test folders are missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    failed: list[str] = []
    for root in TEST_ROOTS:
        print(f"\n=== {root}", flush=True)
        folder = WORKSPACE_ROOT / root
        code = subprocess.call(
            [sys.executable, "-m", "unittest", "discover", "-v", "-s", str(folder), "-p", "test_*.py"],
            cwd=PROJECT_ROOT,
        )
        if code != 0:
            failed.append(root)
    if failed:
        print("\nFailed: " + ", ".join(failed), file=sys.stderr)
        return 1
    print(f"\nAll {len(TEST_ROOTS)} test folders passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
