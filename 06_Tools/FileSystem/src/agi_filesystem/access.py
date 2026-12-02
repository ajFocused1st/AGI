"""Which files a tool may touch: approved folders, readable types, and what is off-limits.

Shared by every tool that opens files (the reader, the document search, table maths), so
they all apply one set of rules. A folder is approved only by the host's configuration
(``SearchRoot``), never by a model's request.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .document_text import EXTRACTED_EXTENSIONS

# .csv and .tsv are extracted as labelled table rows (see document_text).
TEXT_EXTENSIONS = frozenset({".json", ".md", ".rst", ".txt", ".yaml", ".yml"})
# Text files plus documents whose text is extracted (PDF when pypdf is installed, Word).
DEFAULT_ALLOWED_EXTENSIONS = TEXT_EXTENSIONS | EXTRACTED_EXTENSIONS
# Never read, whatever folder they are in: secrets, keys and version-control internals.
DEFAULT_SENSITIVE_NAMES = frozenset(
    {
        ".env",
        ".git",
        ".hg",
        ".ssh",
        ".svn",
        "credentials.json",
        "secrets",
        "tokens.json",
    }
)
DEFAULT_SENSITIVE_SUFFIXES = frozenset({".cer", ".crt", ".der", ".key", ".p12", ".pem", ".pfx"})
WINDOWS_HIDDEN_ATTRIBUTE = getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 0x2)
WINDOWS_REPARSE_ATTRIBUTE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


# The folders one question may read, by root label; None means every approved folder.
# Set by the host around a run (the user picked "Contracts only"), never by a model, and
# carried into the worker threads the tools run in (asyncio.to_thread copies it).
_SCOPE: ContextVar[frozenset[str] | None] = ContextVar("agi_search_scope", default=None)


@contextmanager
def search_scope(labels: frozenset[str] | set[str] | None) -> Iterator[None]:
    """Limit every file tool to these root labels for the duration of the block."""

    token = _SCOPE.set(frozenset(labels) if labels is not None else None)
    try:
        yield
    finally:
        _SCOPE.reset(token)


def in_scope(label: str) -> bool:
    """Whether the current question may read the folder with this root label."""

    scope = _SCOPE.get()
    return scope is None or label in scope


class SearchRoot(BaseModel):
    """A trusted root supplied by application configuration, never tool input."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    label: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    path: Path

    @field_validator("path")
    @classmethod
    def path_must_be_absolute(cls, value: Path) -> Path:
        path_text = os.fspath(value)
        if path_text.startswith(("\\\\", "//")):
            raise ValueError("UNC and device search roots are not allowed")
        if not value.is_absolute():
            raise ValueError("search root path must be absolute")
        return value


def _decode_text(raw: bytes) -> str | None:
    """UTF-8 first; then Windows-1252, the usual encoding of text saved by older Windows
    programs. Both are strict, so a file neither decodes is reported, never garbled."""

    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            continue
    return None
