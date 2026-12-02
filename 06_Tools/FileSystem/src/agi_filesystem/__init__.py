"""Safe file access: approved folders, reading files, and turning documents into text."""

from .access import SearchRoot
from .document_text import PDF_SUPPORTED, DocumentTextExtractor
from .file_reader import (
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    ReadOnlyFileReaderInput,
    ReadOnlyFileReaderOutput,
)

__all__ = [
    "DocumentTextExtractor",
    "PDF_SUPPORTED",
    "ReadOnlyFileReader",
    "ReadOnlyFileReaderConfig",
    "ReadOnlyFileReaderInput",
    "ReadOnlyFileReaderOutput",
    "SearchRoot",
]
