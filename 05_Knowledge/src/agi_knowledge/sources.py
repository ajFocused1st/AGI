"""The document library: folders the user approved for the engine to read.

A folder enters the library only through the user (the console's Library page), never
through a model. Each one is checked against rules that keep the engine out of places it
must not read: drive roots, system and program folders, application data, the engine's
own runtime and source folders, and folders that overlap another approved folder.
File-level rules (no secrets, keys, hidden or oversized files) still apply inside every
folder; see ``agi_filesystem.access``.

The library is kept as JSON beside the run logs (``<runtime_root>/library/sources.json``),
written atomically, so a crash never leaves it half-saved.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

MAX_SOURCES = 16  # the search scans every enabled folder for every question
MAX_NAME_CHARS = 60
# Labels the config's own folders use ("documents1", ...); a library label never takes one.
_CONFIG_LABEL = re.compile(r"^documents\d+$", re.IGNORECASE)


class SourceError(ValueError):
    """A folder that may not be added, or a change the library refuses; the message says why."""


@dataclass(frozen=True)
class LibrarySource:
    label: str  # stable id used in citations and memory ("contracts")
    name: str  # what the user called it ("Contracts 2026")
    path: str  # absolute, resolved
    enabled: bool
    added_at: str  # ISO time

    @property
    def folder(self) -> Path:
        return Path(self.path)


def label_for(name: str, taken: Iterable[str]) -> str:
    """A short, safe label from the folder's name: "Ferry Docs 2026" -> "ferry-docs-2026"."""

    base = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")[:40] or "folder"
    if not base[0].isalnum():
        base = f"f{base}"
    if _CONFIG_LABEL.match(base):
        base = f"lib-{base}"
    used = {label.casefold() for label in taken}
    label, number = base, 2
    while label.casefold() in used:
        label = f"{base}-{number}"
        number += 1
    return label


def _within(path: Path, parent: Path) -> bool:
    try:
        return os.path.commonpath([os.path.normcase(path), os.path.normcase(parent)]) == os.path.normcase(parent)
    except ValueError:  # different drives
        return False


def protected_folders(runtime_root: Path, workspace_root: Path) -> list[tuple[Path, str]]:
    """Folders no library folder may be, or sit inside: (folder, why)."""

    folders: list[tuple[Path, str]] = [
        (runtime_root, "the engine's own runtime folder (logs, memory, caches)"),
    ]
    for variable, why in (
        ("SystemRoot", "the Windows system folder"),
        ("ProgramFiles", "installed programs"),
        ("ProgramFiles(x86)", "installed programs"),
        ("ProgramData", "programs' shared data"),
        ("APPDATA", "application data, which holds settings and sign-ins"),
        ("LOCALAPPDATA", "application data, which holds settings and sign-ins"),
    ):
        value = os.environ.get(variable)
        if value:
            folders.append((Path(value), why))
    # The workspace's code folders; its document folder (12_Documents) stays allowed.
    for child in ("00_Admin", "01_Core", "02_Agents", "03_Cognition", "04_Memory", "06_Tools",
                  "07_Models", "11_Projects", "14_Deployments", "16_Security"):
        folders.append((workspace_root / child, "the engine's own source code"))
    return folders


def check_folder(
    path: str | Path,
    *,
    existing: Iterable[LibrarySource],
    other_roots: Iterable[Path],
    runtime_root: Path,
    workspace_root: Path,
) -> Path:
    """The folder, resolved, if it may be added; raises SourceError saying why not."""

    text = str(path).strip().strip('"')
    if not text:
        raise SourceError("enter a folder path")
    if text.startswith(("\\\\", "//")):
        raise SourceError("network (UNC) folders cannot be added; copy the files to this computer")
    folder = Path(os.path.expandvars(text)).expanduser()
    if not folder.is_absolute():
        raise SourceError("use a full path, such as C:\\Users\\you\\Documents\\Contracts")
    try:
        folder = folder.resolve(strict=True)
    except (OSError, RuntimeError):
        raise SourceError(f"no folder exists at {text}") from None
    if not folder.is_dir():
        raise SourceError(f"{folder} is a file, not a folder")
    if folder.parent == folder:
        raise SourceError("a whole drive cannot be added; choose a folder on it")
    home = Path.home().resolve()
    if folder == home:
        raise SourceError("your whole user folder cannot be added; choose a folder inside it")
    if _within(workspace_root.resolve(), folder):
        raise SourceError("this folder contains the engine's own workspace; choose a narrower folder")
    for protected, why in protected_folders(runtime_root.resolve(), workspace_root.resolve()):
        if _within(folder, protected) or _within(protected, folder):
            raise SourceError(f"{folder} is or contains {why}")
    taken = [Path(source.path) for source in existing] + [Path(root).resolve() for root in other_roots]
    for other in taken:
        if _within(folder, other) or _within(other, folder):
            raise SourceError(f"{folder} overlaps a folder already in the library ({other})")
    return folder


class Library:
    """The approved folders, saved as JSON. Thread-safe; the console's workers share it."""

    def __init__(self, path: Path, *, runtime_root: Path, workspace_root: Path) -> None:
        self._path = path
        self._runtime_root = runtime_root
        self._workspace_root = workspace_root
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def sources(self) -> list[LibrarySource]:
        with self._lock:
            return self._read()

    def enabled(self) -> list[LibrarySource]:
        return [source for source in self.sources() if source.enabled and source.folder.is_dir()]

    def add(self, name: str, path: str | Path, *, other_roots: Iterable[Path] = ()) -> LibrarySource:
        name = " ".join(str(name).split())[:MAX_NAME_CHARS]
        with self._lock:
            sources = self._read()
            if len(sources) >= MAX_SOURCES:
                raise SourceError(f"the library holds at most {MAX_SOURCES} folders; remove one first")
            folder = check_folder(
                path,
                existing=sources,
                other_roots=other_roots,
                runtime_root=self._runtime_root,
                workspace_root=self._workspace_root,
            )
            name = name or folder.name
            source = LibrarySource(
                label=label_for(name, [item.label for item in sources]),
                name=name,
                path=str(folder),
                enabled=True,
                added_at=datetime.now(UTC).isoformat(timespec="seconds"),
            )
            self._write([*sources, source])
            return source

    def set_enabled(self, label: str, enabled: bool) -> LibrarySource:
        with self._lock:
            sources = self._read()
            for index, source in enumerate(sources):
                if source.label == label:
                    sources[index] = replace(source, enabled=enabled)
                    self._write(sources)
                    return sources[index]
        raise SourceError(f"no folder labelled {label!r} in the library")

    def remove(self, label: str) -> LibrarySource:
        with self._lock:
            sources = self._read()
            kept = [source for source in sources if source.label != label]
            if len(kept) == len(sources):
                raise SourceError(f"no folder labelled {label!r} in the library")
            self._write(kept)
            return next(source for source in sources if source.label == label)

    def _read(self) -> list[LibrarySource]:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            return []  # an unreadable file adds nothing; it is rewritten on the next change
        sources = []
        for item in raw.get("sources", []) if isinstance(raw, dict) else []:
            try:
                sources.append(
                    LibrarySource(
                        label=str(item["label"]),
                        name=str(item["name"]),
                        path=str(item["path"]),
                        enabled=bool(item.get("enabled", True)),
                        added_at=str(item.get("added_at", "")),
                    )
                )
            except (KeyError, TypeError):
                continue
        return sources

    def _write(self, sources: list[LibrarySource]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "sources": [asdict(item) for item in sources]}, indent=2)
        handle, temporary = tempfile.mkstemp(dir=self._path.parent, prefix=".sources-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(payload)
            os.replace(temporary, self._path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
