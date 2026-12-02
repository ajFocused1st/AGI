from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from datetime import UTC, date, datetime
from pathlib import Path

from agi_monitoring import RunLogReader, benchmark_history, dashboard, summarise


def record(run_id: str, *, day: str, verdict: str, profile: str = "researcher-real", seconds: float = 4.0,
           confidence: str | None = "high", tools: tuple[str, ...] = ("read_only_file_search",)) -> dict:
    return {
        "run_id": run_id,
        "started_at": f"{day}T10:00:00+00:00",
        "status": "completed",
        "request": {"goal": f"Question {run_id}?"},
        "profile": {"id": profile},
        "evaluation": {"verdict": verdict},
        "metadata": {"confidence": {"level": confidence, "reasons": ["cites 1 document source(s)"]}} if confidence else {},
        "answer_source": "model",
        "duration_ms": seconds * 1000,
        "usage": {"total_tokens": 500},
        "tool_results": [{"tool_name": name, "success": True} for name in tools],
        "errors": [],
    }


class MetricsTests(unittest.TestCase):
    def test_a_run_log_is_summarised(self) -> None:
        summary = summarise(record("a", day="2026-12-01", verdict="passed"))
        self.assertEqual((summary.verdict, summary.confidence, summary.seconds), ("passed", "high", 4.0))
        self.assertIsNone(summarise({"run_id": "broken"}))

    def test_the_dashboard_splits_your_runs_from_benchmarks_and_fills_empty_days(self) -> None:
        runs = [
            summarise(record("a", day="2026-12-01", verdict="passed", seconds=2)),
            summarise(record("b", day="2026-12-02", verdict="failed", confidence="low", seconds=8)),
            summarise(record("c", day="2026-12-02", verdict="passed", profile="researcher-bramble")),
        ]
        mine = dashboard(runs, days=3, own_profiles={"researcher-real"}, scope="mine", today=date(2026, 12, 2))
        self.assertEqual(mine["questions"], 2)
        self.assertEqual(mine["verdicts"], {"passed": 1, "partial": 0, "failed": 1})
        self.assertEqual(mine["confidence"], {"high": 1, "medium": 0, "low": 1})
        self.assertEqual([d["day"] for d in mine["per_day"]], ["2026-11-30", "2026-12-01", "2026-12-02"])
        self.assertEqual(mine["per_day"][0]["passed"], 0)
        self.assertEqual([row["run_id"] for row in mine["attention"]], ["b"])
        bench = dashboard(runs, days=3, own_profiles={"researcher-real"}, scope="benchmarks", today=date(2026, 12, 2))
        self.assertEqual(bench["questions"], 1)

    def test_logs_are_read_once_and_again_only_when_changed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            logs = Path(folder)
            (logs / "a").mkdir()
            path = logs / "a" / "run.json"
            path.write_text(json.dumps(record("a", day=datetime.now(UTC).date().isoformat(), verdict="passed")), encoding="utf-8")
            reader = RunLogReader(logs)
            self.assertEqual([run.verdict for run in reader.recent(None)], ["passed"])
            path.write_text(json.dumps(record("a", day=datetime.now(UTC).date().isoformat(), verdict="failed")), encoding="utf-8")
            later = time.time() + 5
            os.utime(path, (later, later))
            self.assertEqual([run.verdict for run in reader.recent(None)], ["failed"])

    def test_benchmark_history_reports_calibration_from_the_latest_run(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "demo_v1" / "2026-12-02_100000"
            run.mkdir(parents=True)
            (run / "summary.json").write_text(json.dumps({"per_run": [
                {"total": 3, "right": 2, "agreement": 3, "false_passes": []}]}), encoding="utf-8")
            (run / "run1.jsonl").write_text("\n".join(json.dumps(row) for row in [
                {"confidence": "high", "correct": True},
                {"confidence": "high", "correct": True},
                {"confidence": "low", "correct": False},
            ]), encoding="utf-8")
            history = benchmark_history(Path(folder))
        self.assertEqual(history["datasets"][0]["runs"][0]["right"], 2)
        self.assertEqual(history["calibration"], {"high": {"total": 2, "right": 2}, "low": {"total": 1, "right": 0}})


if __name__ == "__main__":
    unittest.main()
