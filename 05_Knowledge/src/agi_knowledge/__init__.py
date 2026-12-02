"""Knowledge: the document library the engine reads from.

- ``sources``: the folders the user approved, the rules a folder must pass, and their
  saved list (``<runtime_root>/library/sources.json``).

Which folders a single question may search (its scope) is enforced by the file tools
themselves; see ``agi_filesystem.access.search_scope``.
"""

from .sources import (
    MAX_SOURCES,
    Library,
    LibrarySource,
    SourceError,
    check_folder,
    label_for,
    protected_folders,
)

__all__ = [
    "MAX_SOURCES",
    "Library",
    "LibrarySource",
    "SourceError",
    "check_folder",
    "label_for",
    "protected_folders",
]
