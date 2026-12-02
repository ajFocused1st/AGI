# Tools

Each folder here is one capability of the body. A capability that exists is its own package
(`src/` inside its folder); the rest are placeholders whose README says what belongs there.

| Folder | Package | What it does |
|---|---|---|
| [Registry](Registry/) | `agi_tool_core` | The tool contract (`BaseTool`) and the permission-checking `ToolRegistry` every tool goes through |
| [FileSystem](FileSystem/) | `agi_filesystem` | Approved folders and what is off-limits (`access.py`), the read-only file reader, documents as text (PDF, Word, Excel, CSV, HTML) |
| [Search](Search/) | `agi_search` | Document search by wording and by meaning (`read_only_file_search`) |
| [Browser](Browser/) | `agi_web` | Web search through Brave, with a daily cap (`web_search`) |
| [Compute](Compute/) | `agi_compute` | The safe calculator and exact table maths (`table_calculate`) |
| Audit, Database, Email, Permissions, Python, Sandboxes, Terminal | - | Not built yet; see each README |

Dependencies run one way only: Registry <- FileSystem <- Search and Compute; Browser needs only
Registry. Shared request, result, definition, risk and permission models come from
`agi_contracts`.

## One front door: `agi_tools`

Everything outside `06_Tools` imports tools from `agi_tools` ([src/agi_tools](src/agi_tools/)),
which re-exports every package above. Older module paths such as `agi_tools.document_text`
or `agi_tools.file_search` are the same module objects, so existing imports keep working.

```python
from agi_contracts import ToolRequest
from agi_tools import Calculator, ReadOnlyFileSearch, ReadOnlyFileSearchConfig, SearchRoot, ToolRegistry

registry = ToolRegistry()
registry.register(Calculator())
registry.register(
    ReadOnlyFileSearch(
        ReadOnlyFileSearchConfig(roots=(SearchRoot(label="docs", path=r"C:\AGI\12_Research"),))
    )
)
decision, result = await registry.execute(
    ToolRequest(tool_name="calculator", arguments={"expression": "37 * 14"}),
    granted_permissions={"calculator.execute"},
)
```

`ToolRegistry.execute` accepts an `AgentProfile`-compatible object or an explicit set of
granted permissions, never both. It records and returns a `PermissionDecision` before invoking
a tool. Unknown tools, missing permissions, unmet approval policy and audit-recorder failures
are denied without dispatch.

## Safety boundaries

- The calculator walks a restricted arithmetic syntax tree: numbers and `+ - * / // %` and
  bounded `**`; no names, attributes, calls or Python source.
- File tools never take a folder from a model: roots are host configuration (`SearchRoot`),
  results name a root label and a relative path, never an absolute one, and each passage
  carries its file's SHA-256 and line bounds for citation checks.
- File access rejects hidden and sensitive names (`.env`, keys, certificates, version-control
  folders), symlinks, Windows reparse points, oversized files, overlapping roots and
  filesystem-root configuration; Windows containment uses normalised paths, `commonpath`,
  resolved-path checks and an opened-file identity check.
- Web search sends only the query, to one fixed host, and stops at its daily cap.

## Tests

`tests/` exercises every package through the front door. With the project environment
(`11_Projects/OperatorResearchEngine/.venv`, which registers all source folders):

```powershell
python -m unittest discover -s C:\AGI\06_Tools\tests -v
```
