"""Document search: finds passages by wording and by meaning in approved folders."""

from .file_search import (
    FileSearchMatch,
    FileSearchOutput,
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    ReadOnlyFileSearchInput,
    SkippedFile,
)
from .semantic import EmbeddingUnavailableError, OllamaPassageEmbedder

__all__ = [
    "EmbeddingUnavailableError",
    "FileSearchMatch",
    "FileSearchOutput",
    "OllamaPassageEmbedder",
    "ReadOnlyFileSearch",
    "ReadOnlyFileSearchConfig",
    "ReadOnlyFileSearchInput",
    "SkippedFile",
]
