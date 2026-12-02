"""Monitoring: what the engine has been doing, from its own run logs and benchmark results.

Every run leaves a log (``<runtime_root>/logs/<run_id>/run.json``) and every benchmark run a
results folder (``<runtime_root>/answer_keys/<dataset>/<stamp>/``). This module reads them
into one dashboard: how many questions, how they were graded, how confident the engine was,
how long they took, which tools it used, which runs need attention, and - from the
benchmarks, where the right answer is known - whether its confidence can be trusted.

Logs are read once and summarised in memory; a log is re-read only when its file changes.
"""

from __future__ import annotations

import json
import statistics
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

MAX_RUNS = 2000
GOAL_CHARS = 160


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    started_at: datetime
    goal: str
    profile: str
    status: str
    verdict: str  # passed / partial / failed / none
    confidence: str | None  # high / medium / low
    confidence_reason: str
    answer_source: str
    seconds: float | None
    tokens: int | None
    tools: tuple[str, ...]
    failed_tools: int
    errors: tuple[str, ...]


def summarise(record: dict[str, Any]) -> RunSummary | None:
    """The few facts the dashboard needs from one run log, or None if it is unreadable."""

    try:
        started = datetime.fromisoformat(str(record["started_at"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    evaluation = record.get("evaluation") or {}
    confidence = (record.get("metadata") or {}).get("confidence") or {}
    results = record.get("tool_results") or []
    duration = record.get("duration_ms")
    tokens = (record.get("usage") or {}).get("total_tokens")
    return RunSummary(
        run_id=str(record.get("run_id", "")),
        started_at=started,
        goal=" ".join(str((record.get("request") or {}).get("goal", "")).split())[:GOAL_CHARS],
        profile=str((record.get("profile") or {}).get("id", "")),
        status=str(record.get("status", "")),
        verdict=str(evaluation.get("verdict") or "none"),
        confidence=confidence.get("level"),
        confidence_reason="; ".join(confidence.get("reasons") or [])[:200],
        answer_source=str(record.get("answer_source") or ""),
        seconds=round(duration / 1000, 2) if isinstance(duration, (int, float)) else None,
        tokens=tokens if isinstance(tokens, int) else None,
        tools=tuple(str(item.get("tool_name", "")) for item in results),
        failed_tools=sum(1 for item in results if not item.get("success")),
        errors=tuple(str(item.get("code", "")) for item in record.get("errors") or []),
    )


class RunLogReader:
    """Summaries of the most recent run logs, cached by file modification time."""

    def __init__(self, logs: Path) -> None:
        self._logs = logs
        self._cache: dict[Path, tuple[int, RunSummary | None]] = {}
        self._lock = threading.Lock()

    def recent(self, since: datetime | None) -> list[RunSummary]:
        if not self._logs.is_dir():
            return []
        cutoff = since.timestamp() if since else None
        folders = []
        for folder in self._logs.iterdir():
            path = folder / "run.json"
            try:
                mtime = path.stat().st_mtime_ns
            except OSError:
                continue
            if cutoff is None or mtime / 1e9 >= cutoff - 86_400:  # a day of slack for slow runs
                folders.append((mtime, path))
        folders.sort(reverse=True)
        summaries: list[RunSummary] = []
        with self._lock:
            for mtime, path in folders[:MAX_RUNS]:
                cached = self._cache.get(path)
                if cached is None or cached[0] != mtime:
                    try:
                        record = json.loads(path.read_text(encoding="utf-8"))
                        summary = summarise(record) if isinstance(record, dict) else None
                    except (OSError, ValueError):
                        summary = None
                    self._cache[path] = (mtime, summary)
                    cached = self._cache[path]
                if cached[1] is not None and (since is None or cached[1].started_at >= since):
                    summaries.append(cached[1])
        return summaries


def _percentile(values: list[float], share: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(share * (len(ordered) - 1))))
    return round(ordered[index], 1)


def dashboard(
    runs: list[RunSummary],
    *,
    days: int | None,
    own_profiles: set[str],
    scope: str = "mine",
    today: date | None = None,
) -> dict[str, Any]:
    """Everything the monitoring page shows for one time range and scope.

    ``scope`` is "mine" (runs made with your own profile, ``own_profiles``), "benchmarks"
    (every other profile: answer keys and test runs) or "all".
    """

    if scope == "mine":
        runs = [run for run in runs if run.profile in own_profiles]
    elif scope == "benchmarks":
        runs = [run for run in runs if run.profile not in own_profiles]
    graded = [run for run in runs if run.verdict in {"passed", "partial", "failed"}]
    verdicts = Counter(run.verdict for run in graded)
    confidence = Counter(run.confidence for run in graded if run.confidence)
    seconds = [run.seconds for run in runs if run.seconds is not None]

    today = today or datetime.now(UTC).date()
    first = (
        today - timedelta(days=days - 1)
        if days
        else min((run.started_at.date() for run in runs), default=today)
    )
    span = max(1, (today - first).days + 1)
    by_day: dict[date, list[RunSummary]] = {first + timedelta(days=offset): [] for offset in range(span)}
    for run in runs:
        day = run.started_at.astimezone(UTC).date()
        if day in by_day:
            by_day[day].append(run)
    per_day = []
    for day, day_runs in by_day.items():
        day_verdicts = Counter(run.verdict for run in day_runs)
        day_seconds = [run.seconds for run in day_runs if run.seconds is not None]
        per_day.append(
            {
                "day": day.isoformat(),
                "passed": day_verdicts["passed"],
                "partial": day_verdicts["partial"],
                "failed": day_verdicts["failed"],
                "median_seconds": round(statistics.median(day_seconds), 1) if day_seconds else None,
            }
        )
    tools = Counter(tool for run in runs for tool in run.tools)
    attention = [
        {
            "run_id": run.run_id,
            "started_at": run.started_at.isoformat(),
            "goal": run.goal,
            "verdict": run.verdict,
            "confidence": run.confidence,
            "reason": run.confidence_reason or ", ".join(run.errors[:3]),
            "profile": run.profile,
        }
        for run in sorted(runs, key=lambda item: item.started_at, reverse=True)
        if run.verdict == "failed" or run.confidence == "low" or run.status == "failed"
    ][:25]
    return {
        "scope": scope,
        "days": days,
        "questions": len(runs),
        "graded": len(graded),
        "verdicts": {key: verdicts[key] for key in ("passed", "partial", "failed")},
        "confidence": {key: confidence[key] for key in ("high", "medium", "low")},
        "seconds": {"median": _percentile(seconds, 0.5), "p90": _percentile(seconds, 0.9)},
        "tokens": sum(run.tokens or 0 for run in runs),
        "per_day": per_day,
        "tools": [{"tool": name, "count": count} for name, count in tools.most_common()],
        "attention": attention,
    }


def benchmark_history(answer_keys: Path, *, per_dataset: int = 6) -> dict[str, Any]:
    """Recent benchmark scores per dataset, and calibration from the latest run of each.

    Calibration is only measurable here: a benchmark knows the right answer, so it shows
    how often answers at each confidence level were actually right.
    """

    datasets: list[dict[str, Any]] = []
    calibration: Counter[str] = Counter()
    calibration_right: Counter[str] = Counter()
    if not answer_keys.is_dir():
        return {"datasets": [], "calibration": {}}
    for folder in sorted(path for path in answer_keys.iterdir() if path.is_dir()):
        runs = []
        for stamp in sorted((path for path in folder.iterdir() if path.is_dir()), reverse=True):
            try:
                summary = json.loads((stamp / "summary.json").read_text(encoding="utf-8"))
                first = summary["per_run"][0]
            except (OSError, ValueError, KeyError, IndexError):
                continue
            runs.append(
                {
                    "stamp": stamp.name,
                    "total": first.get("total", 0),
                    "right": first.get("right", 0),
                    "agreement": first.get("agreement", 0),
                    "false_passes": len(first.get("false_passes") or []),
                }
            )
            if len(runs) == 1:  # the latest run of this dataset carries the calibration
                try:
                    lines = (stamp / "run1.jsonl").read_text(encoding="utf-8").splitlines()
                except OSError:
                    lines = []
                for line in lines:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    level = row.get("confidence")
                    if level in {"high", "medium", "low"}:
                        calibration[level] += 1
                        calibration_right[level] += bool(row.get("correct"))
            if len(runs) >= per_dataset:
                break
        if runs:
            datasets.append({"dataset": folder.name, "runs": runs})
    return {
        "datasets": datasets,
        "calibration": {
            level: {"total": calibration[level], "right": calibration_right[level]}
            for level in ("high", "medium", "low")
            if calibration[level]
        },
    }
