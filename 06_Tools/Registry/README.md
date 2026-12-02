# Registry

`agi_tool_core`: the contract every tool implements and the registry that runs them.

- [base.py](src/agi_tool_core/base.py): `BaseTool` - validates a request against the tool's input model, runs it with a time limit, and returns a `ToolResult` without leaking local paths in errors.
- [registry.py](src/agi_tool_core/registry.py): `ToolRegistry` - an allowlist; records a permission decision before every call and denies unknown tools, missing permissions and unapproved high-risk calls.
