"""The tools of the body, one capability per folder of ``06_Tools``.

This package is the single front door: everything outside ``06_Tools`` imports tools from
``agi_tools``, and each capability lives in its own package beside it:

- ``Registry/``   ``agi_tool_core``  - the tool contract and the permission-checking registry
- ``FileSystem/`` ``agi_filesystem`` - approved folders, reading files, documents as text
- ``Search/``     ``agi_search``     - document search by wording and by meaning
- ``Browser/``    ``agi_web``        - web search
- ``Compute/``    ``agi_compute``    - calculator and table maths

The older module paths (``agi_tools.document_text``, ``agi_tools.file_search`` and so on)
are the very same module objects, so existing imports keep working unchanged.
"""

import sys

from agi_compute import (
    Calculator,
    CalculatorInput,
    CalculatorOutput,
    TableCalculate,
    TableCalculateInput,
    TableCalculateOutput,
)
from agi_compute import calculator, table_calculate
from agi_filesystem import (
    PDF_SUPPORTED,
    DocumentTextExtractor,
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    ReadOnlyFileReaderInput,
    ReadOnlyFileReaderOutput,
    SearchRoot,
    in_scope,
    search_scope,
)
from agi_filesystem import access, document_text, file_reader, table_rows
from agi_search import (
    EmbeddingUnavailableError,
    FileSearchMatch,
    FileSearchOutput,
    OllamaPassageEmbedder,
    ReadOnlyFileSearch,
    ReadOnlyFileSearchConfig,
    ReadOnlyFileSearchInput,
    SkippedFile,
)
from agi_search import file_search, semantic
from agi_tool_core import BaseTool, DecisionRecorder, ToolInputError, ToolRegistry
from agi_tool_core import base, registry
from agi_web import (
    DailySearchCounter,
    WebResult,
    WebSearch,
    WebSearchConfig,
    WebSearchInput,
    WebSearchOutput,
)
from agi_web import web_search

# The old paths name the same modules, so "from agi_tools.document_text import ..." and
# patching a module's attributes in tests behave exactly as before the move.
for _module in (
    access, base, calculator, document_text, file_reader, file_search,
    registry, semantic, table_calculate, table_rows, web_search,
):
    sys.modules[f"{__name__}.{_module.__name__.rsplit('.', 1)[-1]}"] = _module
del _module

__all__ = [
    "BaseTool",
    "Calculator",
    "CalculatorInput",
    "CalculatorOutput",
    "DailySearchCounter",
    "DecisionRecorder",
    "DocumentTextExtractor",
    "EmbeddingUnavailableError",
    "FileSearchMatch",
    "FileSearchOutput",
    "OllamaPassageEmbedder",
    "PDF_SUPPORTED",
    "ReadOnlyFileReader",
    "ReadOnlyFileReaderConfig",
    "ReadOnlyFileReaderInput",
    "ReadOnlyFileReaderOutput",
    "ReadOnlyFileSearch",
    "ReadOnlyFileSearchConfig",
    "ReadOnlyFileSearchInput",
    "SearchRoot",
    "SkippedFile",
    "TableCalculate",
    "TableCalculateInput",
    "TableCalculateOutput",
    "ToolInputError",
    "ToolRegistry",
    "WebResult",
    "WebSearch",
    "WebSearchConfig",
    "WebSearchInput",
    "WebSearchOutput",
    "in_scope",
    "search_scope",
]
